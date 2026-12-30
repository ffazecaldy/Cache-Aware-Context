"""SQLite telemetry store: schema, sessions, API calls, turns, loop warnings, compactions, reads."""

from __future__ import annotations

import pytest

from cache_aware_context.paths import ENV_DB, default_db_path
from cache_aware_context.telemetry.loopguard import analyze_sequence, tool_call_hash
from cache_aware_context.telemetry.store import SCHEMA_VERSION, TelemetryStore, usage_tokens
from conftest import hermes_usage

ZERO_USAGE = {k: 0 for k in ("prompt_tokens", "cached_tokens", "input_tokens", "completion_tokens",
                             "cache_write_tokens", "reasoning_tokens", "total_tokens")}


def _tables(store: TelemetryStore) -> set[str]:
    return {row[0] for row in store._read("SELECT name FROM sqlite_master WHERE type='table'")}


# -- schema / open -------------------------------------------------------------------------

def test_schema_created_versioned_wal_and_idempotent_reopen(tmp_path):
    path = tmp_path / "t.db"
    with TelemetryStore(path) as store:
        assert {"meta", "sessions", "turns", "api_calls", "compactions", "loop_warnings"} <= _tables(store)
        assert store._read("SELECT value FROM meta WHERE key='schema_version'")[0][0] == str(SCHEMA_VERSION)
        assert store._read("PRAGMA journal_mode")[0][0] == "wal"
    with TelemetryStore(path) as reopened:
        assert reopened.counts() == {"sessions": 0, "api_calls": 0, "turns": 0, "loop_warnings": 0, "compactions": 0}


def test_default_path_creates_parent_dirs(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV_DB, str(tmp_path / "nested" / "dir" / "telemetry.db"))
    store = TelemetryStore()
    try:
        assert store.db_path.exists()
    finally:
        store.close()


def test_default_db_path_env_override(monkeypatch, tmp_path):
    monkeypatch.delenv(ENV_DB, raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert default_db_path() == tmp_path / "cache-aware-context" / "telemetry.db"
    monkeypatch.setenv(ENV_DB, str(tmp_path / "custom.db"))
    assert default_db_path() == tmp_path / "custom.db"


# -- usage coercion --------------------------------------------------------------------------

def test_usage_tokens_maps_hermes_cache_read_key():
    tokens = usage_tokens(hermes_usage(prompt=1000, cached=800, input_=200, completion=50, reasoning=7))
    assert tokens == {"prompt_tokens": 1000, "cached_tokens": 800, "input_tokens": 200, "completion_tokens": 50,
                      "cache_write_tokens": 0, "reasoning_tokens": 7, "total_tokens": 1050}
    assert usage_tokens({}) == ZERO_USAGE
    assert usage_tokens(None) == ZERO_USAGE
    assert usage_tokens("garbage") == ZERO_USAGE


def test_usage_tokens_rejects_bools_negatives_and_keeps_floats():
    tokens = usage_tokens({"prompt_tokens": -5, "completion_tokens": True, "total_tokens": 3.9, "cached_tokens": 2})
    assert tokens["prompt_tokens"] == 0 and tokens["completion_tokens"] == 0
    assert tokens["total_tokens"] == 3 and tokens["cached_tokens"] == 2


# -- sessions -------------------------------------------------------------------------------

def test_upsert_session_identity_and_start_count(store):
    first = store.upsert_session(hermes_home="h", session_id="s1", model="glm-5.4", platform="cli",
                                 context_length=2000, engine_version="0.1.0", now=1.0)
    again = store.upsert_session(hermes_home="h", session_id="s1", model="glm-5.5", platform="tui", now=2.0)
    assert first == again
    row = store.get_session(first)
    assert row["start_count"] == 2
    assert row["model"] == "glm-5.5" and row["platform"] == "tui"
    assert row["context_length"] == 2000 and row["engine_version"] == "0.1.0" and row["started_at"] == 1.0
    other = store.upsert_session(hermes_home="other", session_id="s1")
    assert other != first
    store.end_session(first, message_count=7, now=3.0)
    row = store.get_session(first)
    assert row["ended_at"] == 3.0 and row["message_count"] == 7
    assert [r["id"] for r in store.session_rows(limit=1)] == [other]  # newest first: created last (real clock)


# -- api calls ------------------------------------------------------------------------------

def test_record_api_call_uses_hermes_usage_dict_keys(store):
    row = store.upsert_session(hermes_home="h", session_id="s")
    first = store.record_api_call(row, usage=hermes_usage(prompt=1000, cached=0, input_=1000),
                                  latency_ms=120.0, request_messages=12, now=1.0)
    second = store.record_api_call(row, usage=hermes_usage(prompt=1000, cached=800, input_=200), latency_ms=80.0, now=2.0)
    assert (first, second) == (1, 2)
    calls = store.api_calls_for(row)
    assert [c["seq"] for c in calls] == [1, 2]
    assert (calls[1]["cached_tokens"], calls[1]["input_tokens"], calls[1]["prompt_tokens"]) == (800, 200, 1000)
    assert calls[1]["cache_hit_ratio"] == pytest.approx(0.8)
    assert calls[0]["cache_hit_ratio"] == 0.0 and calls[0]["request_messages"] == 12 and calls[0]["latency_ms"] == 120.0
    assert store.get_session(row)["api_call_count"] == 2


def test_usage_less_response_recorded_as_unavailable(store):
    row = store.upsert_session(hermes_home="h", session_id="s")
    store.record_api_call(row, usage={}, usage_available=False)
    call = store.api_calls_for(row)[0]
    assert call["usage_available"] == 0 and call["prompt_tokens"] == 0 and call["latency_ms"] is None


def test_stamp_turn_on_api_calls_attaches_last_n_only(store):
    row = store.upsert_session(hermes_home="h", session_id="s")
    for _ in range(3):
        store.record_api_call(row, usage=hermes_usage())
    turn = store.record_turn(row, seq=1, analysis=analyze_sequence([]), api_call_count=2)
    assert store.stamp_turn_on_api_calls(row, turn, 2) == 2
    assert [c["turn_row"] for c in store.api_calls_for(row)] == [None, turn, turn]
    assert store.stamp_turn_on_api_calls(row, turn, 0) == 0


# -- turns / loop warnings ---------------------------------------------------------------------

def _same_call_hash() -> str:
    return tool_call_hash({"function": {"name": "terminal", "arguments": '{"command": "ls"}'}})


def test_record_turn_emits_loop_warnings_and_repeated_sequence(store):
    row = store.upsert_session(hermes_home="h", session_id="s")
    analysis = analyze_sequence([_same_call_hash()] * 3)
    assert analysis.warning_kinds == ("consecutive_run",)
    turn1 = store.record_turn(row, seq=1, analysis=analysis, usage=hermes_usage(), turn_id="t1", api_call_count=1)
    turn = store.turns_for(row)[0]
    assert (turn["tool_call_count"], turn["repeated_calls"], turn["max_consecutive_run"]) == (3, 2, 3)
    assert turn["loop_warning"] == "consecutive_run" and turn["cached_tokens"] == 800 and turn["prompt_tokens"] == 1000
    warnings = store.warnings_for(row)
    assert [w["kind"] for w in warnings] == ["consecutive_run"] and warnings[0]["turn_row"] == turn1
    # identical ordered sequence in a later turn of the same session -> sequence_repeat
    store.record_turn(row, seq=2, analysis=analysis, usage=None)
    second = store.turns_for(row)[1]
    assert second["sequence_repeated"] == 1 and second["loop_warning"] == "consecutive_run,sequence_repeat"
    assert second["prompt_tokens"] == 0
    assert [w["kind"] for w in store.warnings_for(row)] == ["consecutive_run", "consecutive_run", "sequence_repeat"]
    assert store.get_session(row)["turn_count"] == 2


def test_single_call_sequence_is_not_a_repeated_sequence(store):
    row = store.upsert_session(hermes_home="h", session_id="s")
    analysis = analyze_sequence([_same_call_hash()])
    store.record_turn(row, seq=1, analysis=analysis)
    store.record_turn(row, seq=2, analysis=analysis)
    turns = store.turns_for(row)
    assert turns[0]["sequence_hash"] is not None and turns[0]["loop_warning"] is None
    assert turns[1]["sequence_repeated"] == 0 and turns[1]["loop_warning"] is None
    assert store.warnings_for(row) == []


def test_record_turn_tool_hashes_are_json_list_in_order(store):
    row = store.upsert_session(hermes_home="h", session_id="s")
    hashes = ["a" * 16, "b" * 16]
    store.record_turn(row, seq=1, analysis=analyze_sequence(hashes))
    import json
    assert json.loads(store.turns_for(row)[0]["tool_hashes"]) == hashes


# -- compactions ---------------------------------------------------------------------------------

def test_compaction_lifecycle_roundtrip(store):
    row = store.upsert_session(hermes_home="h", session_id="s")
    store.record_compaction_started(row, attempt_id="a1", trigger="auto", approx_tokens=150000,
                                    message_count=10, now=1.0)
    store.record_compaction_ended(row, attempt_id="a1", committed=True, now=2.0)
    store.record_compaction_ended(row, attempt_id="a2", committed=False, now=3.0)  # never saw "started"
    rows = store._read("SELECT * FROM compactions ORDER BY id")
    assert [(r["attempt_id"], r["committed"], r["ended_at"]) for r in rows] == [("a1", 1, 2.0), ("a2", 0, 3.0)]
    assert rows[0]["approx_tokens"] == 150000 and rows[0]["message_count"] == 10 and rows[0]["trigger"] == "auto"
    assert store.compaction_count(row) == 2


# -- aggregated reads ------------------------------------------------------------------------------

def test_all_session_metrics_exact_latency_percentiles(store):
    s1 = store.upsert_session(hermes_home="h", session_id="s1", model="glm-5.4", now=1.0)
    store.record_api_call(s1, usage=hermes_usage(prompt=1000, cached=0, input_=1000), latency_ms=100.0)
    store.record_api_call(s1, usage=hermes_usage(prompt=1000, cached=1000, input_=0), latency_ms=300.0)
    store.record_turn(s1, seq=1, analysis=analyze_sequence([_same_call_hash()] * 3), api_call_count=2)
    s2 = store.upsert_session(hermes_home="h", session_id="s2", now=5.0)
    store.record_api_call(s2, usage=hermes_usage(prompt=500, cached=100, input_=400), latency_ms=200.0)
    store.record_api_call(s2, usage=hermes_usage(prompt=500, cached=200, input_=300), latency_ms=200.0)
    metrics, summary = store.all_session_metrics()
    assert sorted(m.api_calls for m in metrics) == [2, 2]
    assert [m.session_id for m in metrics] == ["s2", "s1"]  # newest first
    assert summary.api_calls == 4 and summary.turns == 1 and summary.tool_calls == 3
    assert summary.p50_latency_ms == pytest.approx(200.0) and summary.p95_latency_ms == pytest.approx(285.0)
    assert summary.cache_hit_ratio == pytest.approx(1300 / 3000)
    # s1: uncached 1000, first prompt 1000 -> 0 waste; s2: uncached 700, first prompt 500 -> 200 waste
    assert summary.uncached_waste_tokens == 200
    first = next(m for m in metrics if m.session_id == "s1")
    assert first.first_call_prompt_tokens == 1000 and first.uncached_waste_tokens == 0
    second = next(m for m in metrics if m.session_id == "s2")
    assert second.input_tokens == 700 and second.uncached_waste_tokens == 200
    assert first.warning_turns == 1 and first.cache_hit_ratio == pytest.approx(0.5)
    assert store.counts() == {"sessions": 2, "api_calls": 4, "turns": 1, "loop_warnings": 1, "compactions": 0}
    with pytest.raises(KeyError):
        store.session_metrics(999)


def test_read_only_store_refuses_writes(tmp_path):
    path = tmp_path / "t.db"
    with TelemetryStore(path) as store:
        store.upsert_session(hermes_home="h", session_id="s")
    read_only = TelemetryStore(path, read_only=True)
    try:
        assert read_only.counts()["sessions"] == 1
        with pytest.raises(RuntimeError):
            read_only.upsert_session(hermes_home="h", session_id="x")
    finally:
        read_only.close()
    with pytest.raises(FileNotFoundError):
        TelemetryStore(tmp_path / "missing.db", read_only=True)
