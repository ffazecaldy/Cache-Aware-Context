"""Read-only historical Hermes importer: read-only access, idempotency, live rows never clobbered, --include-memory, CLI."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from cache_aware_context.cli import main
from cache_aware_context.retrieval.embedder import HashedNgramEmbedder
from cache_aware_context.retrieval.hybrid import HybridEngine
from cache_aware_context.telemetry.hermes_importer import (
    MEMORY_SESSION_SOURCES, HermesHistoryError, HermesHistoryImporter, open_history_readonly,
)
from cache_aware_context.telemetry.store import SCHEMA_VERSION, SOURCE_HISTORY, SOURCE_LIVE, TelemetryStore

STATE_DDL = """
CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT, model TEXT, started_at REAL, ended_at REAL, message_count INTEGER,
                       tool_call_count INTEGER, input_tokens INTEGER, output_tokens INTEGER, cache_read_tokens INTEGER,
                       cache_write_tokens INTEGER, reasoning_tokens INTEGER, api_call_count INTEGER);
CREATE TABLE messages (id TEXT PRIMARY KEY, session_id TEXT, role TEXT, content TEXT, timestamp REAL, active INTEGER, display_kind TEXT);
"""
USER_TEXT = "Please explain how the prefix lock keeps the KV cache warm across turns in the context engine."
ASSISTANT_TEXT = "The prefix lock returns identical system message objects every turn so the provider reuses the cached prefix."
SHARED_TEXT = "Shared answer about knapsack budget allocation that appears in two different sessions verbatim."
CRON_ONLY = "Cron job report about nightly backups and log rotation that must never reach the memory index."
SUBAGENT_ONLY = "Subagent delegated research about quantum error correction thresholds that must never reach memory."
INACTIVE = "Superseded older revision of an answer about wasm streaming compilation that was edited away."
SHORT = "too short"
SWITCH = "Model switched to glm-5.4 because of a fallback policy decision for this particular session."


def _state_db(tmp_path: Path) -> Path:
    """Synthetic ``state.db``: 4 sessions with usage + 1 empty one, plus messages in every category the importer filters."""
    path = tmp_path / "state.db"
    conn = sqlite3.connect(path)
    conn.executescript(STATE_DDL)
    sessions = [
        ("desk-1", "desktop", "glm-5.4", 1_793_000_000.0, 1_793_000_900.0, 12, 4, 1_000, 500, 9_000, 0, 10, 3),
        ("cli-1", "cli", "glm-5.3-flash", 1_793_001_000.0, None, 7, 0, 2_000, 300, 18_000, 100, 0, 2),
        ("cron-1", "cron", "glm-5.3-flash", 1_793_002_000.0, 1_793_002_100.0, 2, 0, 500, 100, 0, 0, 0, 1),
        ("sub-1", "subagent", "glm-5.3-flash", 1_793_003_000.0, 1_793_003_050.0, 3, 1, 300, 80, 0, 0, 5, 1),
        ("empty-1", "desktop", "glm-5.4", 1_793_004_000.0, None, 0, 0, 0, 0, 0, 0, 0, 0),
    ]
    conn.executemany("INSERT INTO sessions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", sessions)
    messages = [
        ("m1", "desk-1", "user", USER_TEXT, 1_793_000_100.0, 1, None),
        ("m2", "desk-1", "assistant", ASSISTANT_TEXT, 1_793_000_200.0, 1, None),
        ("m3", "desk-1", "assistant", SHARED_TEXT, 1_793_000_300.0, 1, None),
        ("m4", "cli-1", "assistant", SHARED_TEXT, 1_793_001_100.0, 1, None),          # duplicate content -> dedupe
        ("m5", "cron-1", "user", CRON_ONLY, 1_793_002_000.0, 1, None),                 # non-conversational source
        ("m6", "sub-1", "assistant", SUBAGENT_ONLY, 1_793_003_000.0, 1, None),         # subagent source
        ("m7", "desk-1", "assistant", INACTIVE, 1_793_000_050.0, 0, None),             # superseded
        ("m8", "desk-1", "user", SHORT, 1_793_000_150.0, 1, None),                     # too short
        ("m9", "desk-1", "assistant", SWITCH, 1_793_000_160.0, 1, "model_switch"),     # system-ish display kind
        ("m10", "desk-1", "tool", '{"status":"ok"}', 1_793_000_170.0, 1, None),        # tool role
    ]
    conn.executemany("INSERT INTO messages VALUES (?,?,?,?,?,?,?)", messages)
    conn.commit()
    conn.close()
    return path


def _counts(db: Path) -> dict[str, int]:
    conn = sqlite3.connect(db)
    try:
        return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("sessions", "api_calls")}
    finally:
        conn.close()


def test_history_db_is_opened_strictly_read_only(tmp_path):
    state = _state_db(tmp_path)
    before = (state.stat().st_size, state.stat().st_mtime_ns)
    with open_history_readonly(state) as conn:
        assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM sessions")
    assert (state.stat().st_size, state.stat().st_mtime_ns) == before


def test_import_is_idempotent_and_tags_rows_by_source(tmp_path):
    state = _state_db(tmp_path)
    tel, mem = tmp_path / "tel.db", tmp_path / "mem.db"
    before = (state.stat().st_size, state.stat().st_mtime_ns)
    importer = HermesHistoryImporter(state, tel, mem)
    report = importer.run()
    assert (report.sessions_found, report.sessions_imported, report.aggregate_rows) == (4, 4, 4)  # the empty session is not history
    assert report.by_source == {"desktop": 1, "cli": 1, "cron": 1, "subagent": 1} and not mem.exists()
    assert (state.stat().st_size, state.stat().st_mtime_ns) == before  # read-only, never touched
    with TelemetryStore(tel, read_only=True) as s:
        assert s.counts()["sessions"] == 4 and s.counts()["api_calls"] == 4
        sources = s.session_sources(str(state.resolve().parent))
        assert s.session_sources() == sources  # no home filter -> every row
        assert set(sources.values()) == {SOURCE_HISTORY} and sources["desk-1"] == SOURCE_HISTORY
        rows = s.session_rows()
        desk = next(r for r in rows if r["session_id"] == "desk-1")
        assert desk["source"] == SOURCE_HISTORY and desk["platform"] == "desktop" and desk["engine_version"] == "hermes_history"
        assert desk["api_call_count"] == 3 and desk["turn_count"] == 12 and desk["started_at"] == pytest.approx(1_793_000_000.0)
        call = s.api_calls_for(desk["id"])[0]
        assert call["source"] == SOURCE_HISTORY and call["prompt_tokens"] == 10_000 and call["cached_tokens"] == 9_000
        assert call["completion_tokens"] == 500 and call["reasoning_tokens"] == 10 and call["cache_hit_ratio"] == pytest.approx(0.9)
        assert s._read("SELECT value FROM meta WHERE key = 'schema_version'")[0][0] == str(SCHEMA_VERSION)
    again = importer.run()
    assert (again.sessions_imported, again.sessions_already_imported, again.aggregate_rows) == (0, 4, 0)
    assert _counts(tel) == {"sessions": 4, "api_calls": 4}


def test_live_plugin_rows_are_never_clobbered(tmp_path):
    state = _state_db(tmp_path)
    tel = tmp_path / "tel.db"
    home = str(tmp_path / "hermes-home")  # the plugin's own hermes_home convention differs from the importer's key
    with TelemetryStore(tel) as s:  # the plugin already recorded session cli-1 live, per call
        row = s.upsert_session(hermes_home=home, session_id="cli-1", model="glm-5.3-flash", platform="cli")
        s.record_api_call(row, usage={"prompt_tokens": 100, "cached_tokens": 90, "input_tokens": 10, "completion_tokens": 5, "total_tokens": 105, "cache_read_tokens": 90, "cache_write_tokens": 0, "reasoning_tokens": 0}, latency_ms=7.0)
        s.record_api_call(row, usage={"prompt_tokens": 200, "cached_tokens": 0, "input_tokens": 200, "completion_tokens": 5, "total_tokens": 205, "cache_read_tokens": 0, "cache_write_tokens": 0, "reasoning_tokens": 0}, latency_ms=9.0)
    report = HermesHistoryImporter(state, tel, tmp_path / "mem.db").run()
    assert report.sessions_skipped_live == 1 and report.sessions_imported == 3
    with TelemetryStore(tel, read_only=True) as s:
        assert s.session_sources(home)["cli-1"] == SOURCE_LIVE
        live = next(r for r in s.session_rows() if r["session_id"] == "cli-1")
        calls = s.api_calls_for(live["id"])
        assert len(calls) == 2 and all(c["source"] == SOURCE_LIVE for c in calls)  # no aggregate row mixed in
        assert sum(c["prompt_tokens"] for c in calls) == 300


def test_include_memory_indexes_only_past_conversations_and_dedupes(tmp_path):
    state = _state_db(tmp_path)
    tel, mem = tmp_path / "tel.db", tmp_path / "mem.db"
    report = HermesHistoryImporter(state, tel, mem).run(include_memory=True)
    assert report.memory_sessions == 2 and report.memory_messages == 4 and report.memory_chunks_added >= 3 and report.memory_duplicates >= 1
    assert MEMORY_SESSION_SOURCES == ("desktop", "cli", "tui", "local")
    with HybridEngine(mem, embedder=HashedNgramEmbedder(384), read_only=True) as engine:
        paths = {c.path for c in engine._chunks.values()}
        assert paths and all(p.startswith("history/") for p in paths) and "cli-1" not in "".join(paths)  # real ids never become paths
        assert engine.search("KV cache warm prefix lock", k=3, mode="bm25")[0].chunk.path.endswith("m1.md") or engine.search("KV cache warm prefix lock", k=3, mode="bm25")
        for excluded in ("nightly backups log rotation", "quantum error correction", "wasm streaming", "fallback policy decision"):
            assert not any(excluded.split()[0] in c.text and excluded in c.text for c in engine._chunks.values())
        assert engine.stats()["chunks"] == report.memory_chunks_added
    again = HermesHistoryImporter(state, tel, mem).run(include_memory=True)
    assert again.memory_chunks_added == 0 and again.memory_duplicates >= 3  # re-run is a no-op (content hash + deterministic paths)
    with HybridEngine(mem, embedder=HashedNgramEmbedder(384), read_only=True) as engine:
        assert engine.stats()["chunks"] == report.memory_chunks_added


def test_dry_run_writes_nothing(tmp_path):
    state = _state_db(tmp_path)
    tel, mem = tmp_path / "missing" / "tel.db", tmp_path / "mem.db"
    report = HermesHistoryImporter(state, tel, mem).run(include_memory=True, dry_run=True)
    assert report.dry_run and (report.sessions_imported, report.sessions_found) == (4, 4) and report.memory_messages == 4
    assert not tel.exists() and not tel.parent.exists() and not mem.exists()


def test_dry_run_tolerates_a_schema_v3_telemetry_db_opened_read_only(tmp_path):
    state = _state_db(tmp_path)
    tel = tmp_path / "v3.db"
    with TelemetryStore(tel) as s:  # full schema, then the ``source`` column removed -> exactly a pre-schema-4 DB (plugin-only rows)
        row = s.upsert_session(hermes_home=str(state.resolve().parent), session_id="cli-1", model="glm-5.3-flash", platform="cli")
        s.record_api_call(row, usage={"prompt_tokens": 50, "cached_tokens": 40, "input_tokens": 10, "completion_tokens": 1, "total_tokens": 51, "cache_read_tokens": 40, "cache_write_tokens": 0, "reasoning_tokens": 0})
    conn = sqlite3.connect(tel)
    conn.execute("ALTER TABLE sessions DROP COLUMN source")
    conn.execute("ALTER TABLE api_calls DROP COLUMN source")
    conn.execute("INSERT OR REPLACE INTO meta VALUES('schema_version', '3')")
    conn.commit(); conn.close()
    before = tel.read_bytes()
    with TelemetryStore(tel, read_only=True) as s:
        assert s.session_sources(str(state.resolve().parent)) == {"cli-1": SOURCE_LIVE}
    report = HermesHistoryImporter(state, tel, tmp_path / "mem.db").run(dry_run=True)
    assert (report.sessions_skipped_live, report.sessions_imported) == (1, 3)
    assert tel.read_bytes() == before  # still read-only: the v3 DB was not migrated by a dry run
    report = HermesHistoryImporter(state, tel, tmp_path / "mem.db").run()  # the real import migrates it additively
    assert (report.sessions_skipped_live, report.sessions_imported) == (1, 3)
    with TelemetryStore(tel, read_only=True) as s:
        assert s.counts()["sessions"] == 4 and s.session_sources()["cli-1"] == SOURCE_LIVE
        assert s._read("SELECT value FROM meta WHERE key = 'schema_version'")[0][0] == str(SCHEMA_VERSION)


def test_missing_or_foreign_history_db_is_an_error(tmp_path):
    missing = tmp_path / "nope" / "state.db"
    with pytest.raises(HermesHistoryError, match="not found"):
        HermesHistoryImporter(missing, tmp_path / "tel.db").run()
    assert not missing.exists() and not (tmp_path / "tel.db").exists()
    foreign = tmp_path / "foreign.db"
    sqlite3.connect(foreign).close()
    with pytest.raises(HermesHistoryError, match="sessions/messages"):
        open_history_readonly(foreign)


def test_cli_import_hermes_reports_counts_only(tmp_path, capsys):
    state = _state_db(tmp_path)
    tel = tmp_path / "tel.db"
    assert main(["import-hermes", "--hermes-db", str(state), "--db", str(tel), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["sessions_imported"] == 4 and data["sessions_found"] == 4 and data["dry_run"] is False
    assert main(["import-hermes", "--hermes-db", str(state), "--db", str(tel), "--include-memory", "--memory-db", str(tmp_path / "mem.db")]) == 0
    out = capsys.readouterr().out
    assert "Imported 0 historical sessions" in out and "read-only" in out and "chunks added" in out
    for private in (USER_TEXT, ASSISTANT_TEXT, "desk-1", "cli-1"):
        assert private not in out  # never content, never session ids
    assert main(["import-hermes", "--hermes-db", str(tmp_path / "missing.db"), "--db", str(tel)]) == 1
    assert "error:" in capsys.readouterr().err
