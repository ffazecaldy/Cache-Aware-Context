"""CLI: report (table + json), index, search, path, missing-DB guidance."""

from __future__ import annotations

import json

import pytest

from cache_aware_context.cli import main
from cache_aware_context.paths import ENV_DB
from cache_aware_context.retrieval.hybrid import default_memory_db_path
from cache_aware_context.telemetry.loopguard import analyze_sequence, tool_call_hash
from cache_aware_context.telemetry.store import TelemetryStore
from conftest import hermes_usage


def _seed(path, sessions=1):
    with TelemetryStore(path) as store:
        for n in range(sessions):
            row = store.upsert_session(hermes_home="h", session_id=f"sess-{n:08d}", model="glm-5.4",
                                       platform="cli", now=1.0 + n)
            store.record_api_call(row, usage=hermes_usage(prompt=1000, cached=900, input_=100), latency_ms=120.0, now=1.0)
            store.record_api_call(row, usage=hermes_usage(prompt=1000, cached=950, input_=50), latency_ms=300.0, now=2.0)
            store.record_turn(row, seq=1, analysis=analyze_sequence([tool_call_hash({"function": {"name": "t", "arguments": "{}"}})] * 3), usage=hermes_usage(), api_call_count=2)


# -- report ------------------------------------------------------------------------------------------

def test_report_table(capsys, tmp_path):
    db = tmp_path / "t.db"
    _seed(db)
    assert main(["report", "--db", str(db)]) == 0
    out = capsys.readouterr().out
    assert "sess-00000000" in out and "glm-5.4" in out and "SUMMARY" in out
    assert "cache_hit_ratio= 92.5%" in out and "p50=210ms" in out and "p95=291ms" in out
    assert "loop warnings: turns=1" in out and str(db) in out
    assert "hit%" in out and "waste_tok" in out


def test_report_json(capsys, tmp_path):
    db = tmp_path / "t.db"
    _seed(db)
    assert main(["report", "--db", str(db), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["api_calls"] == 2 and payload["summary"]["warning_turns"] == 1
    assert payload["sessions"][0]["cache_hit_ratio"] == pytest.approx(0.925)
    assert payload["sessions"][0]["p95_latency_ms"] == pytest.approx(291.0)


def test_report_limit_keeps_newest(capsys, tmp_path):
    db = tmp_path / "t.db"
    _seed(db, sessions=3)
    assert main(["report", "--db", str(db), "--limit", "1", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [s["session_id"] for s in payload["sessions"]] == ["sess-00000002"]


def test_report_empty_db_prints_message(capsys, tmp_path):
    db = tmp_path / "empty.db"
    with TelemetryStore(db):
        pass
    assert main(["report", "--db", str(db)]) == 0
    assert "No sessions recorded yet" in capsys.readouterr().out


def test_report_missing_db_exits_2_with_enable_instructions(capsys, tmp_path):
    with pytest.raises(SystemExit) as info:
        main(["report", "--db", str(tmp_path / "nope.db")])
    assert info.value.code == 2
    err = capsys.readouterr().err
    assert "hermes config set context.engine cache-aware-telemetry" in err and "No telemetry DB yet" in err


def test_path_command(capsys, monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_DB, str(tmp_path / "x.db"))
    assert main(["path"]) == 0
    out = capsys.readouterr().out
    assert str(tmp_path / "x.db") in out and "exists=False" in out


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as info:
        main(["--version"])
    assert info.value.code == 0 and "cache-aware-context" in capsys.readouterr().out


# -- index / search ------------------------------------------------------------------------------------

def _corpus(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "packer.py").write_text("import os\n\ndef choose_blocks(budget):\n    \"\"\"Pick context blocks with a 0/1 knapsack under the token budget.\"\"\"\n    return budget\n", encoding="utf-8")
    (src / "notes.md").write_text("# Retrieval\n\n" + "Reciprocal rank fusion combines BM25 and vector rankings. " * 4 + "\n", encoding="utf-8")
    (src / "image.png").write_bytes(b"\x89PNG")
    return src


def test_index_and_search(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("CACHE_AWARE_EMBED_URL", raising=False)
    db = tmp_path / "memory.db"
    src = _corpus(tmp_path)
    assert main(["index", str(src), "--db", str(db), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["added"] == 2 and payload["duplicates"] == 0 and payload["removed"] == 0 and payload["stats"]["chunks"] == 2
    # re-indexing an unchanged tree is a no-op
    assert main(["index", str(src), "--db", str(db)]) == 0
    out = capsys.readouterr().out
    assert "added 0" in out and "duplicates 2" in out and "hashed-ngram" in out
    assert main(["search", "knapsack budget blocks", "--db", str(db), "--k", "1", "--json", "--mode", "hybrid"]) == 0
    results = json.loads(capsys.readouterr().out)["results"]
    assert results[0]["path"] == "packer.py" and results[0]["ranks"] == {"bm25": 1, "vector": 1}
    assert main(["search", "knapsack budget blocks", "--db", str(db), "--k", "1", "--json"]) == 0   # default mode: embedder-aware
    default = json.loads(capsys.readouterr().out)
    assert default["mode"] == "bm25" and default["results"][0]["ranks"] == {"bm25": 1}   # hashed-ngram embedder -> bm25 (BEIR-audited default)
    assert main(["search", "reciprocal rank fusion", "--db", str(db), "--mode", "bm25"]) == 0
    text = capsys.readouterr().out
    assert "notes.md:" in text and "[bm25#1]" in text and "vector#" not in text  # bm25-only: no vector ranking computed
    assert main(["search", "nothing", "--db", str(db), "--k", "0"]) == 0
    assert "(no results)" in capsys.readouterr().out


def test_index_include_exclude_and_errors(tmp_path, capsys):
    db = tmp_path / "memory.db"
    src = _corpus(tmp_path)
    assert main(["index", str(src), "--db", str(db), "--include", "md", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["added"] == 1
    assert main(["index", str(src / "notes.md"), "--db", str(db)]) == 0  # single file
    assert main(["index", str(tmp_path / "missing"), "--db", str(db)]) == 1
    assert "does not exist" in capsys.readouterr().err


def test_search_without_index_exits_2(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("CACHE_AWARE_MEMORY_DB", str(tmp_path / "none.db"))
    assert default_memory_db_path() == tmp_path / "none.db"
    assert main(["search", "x"]) == 2
    assert "No memory index yet" in capsys.readouterr().err
