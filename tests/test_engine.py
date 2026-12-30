"""The pass-through engine against mocked Hermes payloads shaped exactly like the real contract."""

from __future__ import annotations

import json
import sqlite3
import time

import pytest

from cache_aware_context import __version__
from cache_aware_context.plugin.engine import ENGINE_NAME, CacheAwareTelemetryEngine
from cache_aware_context.telemetry.loopguard import tool_call_hash
from conftest import FakeHost, FakeStock, TurnSnapshot, assistant_row, hermes_usage, tool_call, user_row


# -- identity / request passthrough ----------------------------------------------------------

def test_engine_identity_and_request_untouched(engine):
    assert ENGINE_NAME == "cache-aware-telemetry" == engine.name
    assert len(ENGINE_NAME) <= 64 and ENGINE_NAME.replace("-", "").isalnum()  # loader name regex
    messages = [user_row("hi")]
    assert engine.select_context(messages, conversation_messages=messages,
                                 incoming_message=messages[0], budget_tokens=200_000) is None
    assert messages == [user_row("hi")]


# -- host binding / attribute forwarding --------------------------------------------------------

def test_bind_host_pulls_stock_state_and_forwards_private_writes(engine, stock):
    stock.last_prompt_tokens, stock.threshold_tokens = 123, 777
    host = FakeHost(stock)
    engine.bind_host(host)
    assert host.stock_requests == 1
    assert engine.last_prompt_tokens == 123 and engine.threshold_tokens == 777
    assert engine.threshold_percent == 0.5  # the stock's value, not the ABC default
    # Compressor-private write lands on the stock only, and later reads follow the stock
    engine._context_probed = False
    assert "_context_probed" not in vars(engine) and stock._context_probed is False
    stock._context_probed = True
    assert engine._context_probed is True
    # Policy knob is mirrored on both
    engine.threshold_percent = 0.6
    assert (engine.threshold_percent, stock.threshold_percent) == (0.6, 0.6)
    # Engine-only attribute stays on the engine
    engine.model_thresholds = {"glm": 0.5}
    assert engine.model_thresholds == {"glm": 0.5} and not hasattr(stock, "model_thresholds")
    # Stock methods resolve through the wrapper (host calls bind_session_state when it exists)
    assert engine.bind_session_state.__self__ is stock
    with pytest.raises(AttributeError):
        engine.does_not_exist_anywhere


def test_bind_host_without_stock_falls_open(engine):
    class BrokenHost:
        def stock_compressor(self):
            raise RuntimeError("no stock")

    engine.bind_host(BrokenHost())
    messages = [user_row("x")]
    assert engine.should_compress(10**9) is False
    assert engine.compress(messages) == messages
    assert engine.has_content_to_compress(messages) is True
    assert engine.prune_tool_results_only(messages) == (messages, 0)
    assert engine.should_compress_info(10) == (False, None)
    assert engine.should_compress_preflight(messages) is False
    assert engine.should_defer_preflight_to_real_usage(1) is False
    assert engine.get_automatic_compaction_status_message(phase="preflight", default_message="dm") == "dm"


def test_update_model_runs_before_bind_host_in_host_order(engine, stock):
    engine.update_model("glm-5.4", 200_000)
    assert engine.context_length == 200_000 and engine.threshold_tokens == 150_000
    engine.bind_host(FakeHost(stock))
    assert engine.context_length == 200_000 and engine.threshold_tokens == 100_000  # stock's 0.5 threshold
    engine.update_model("glm-5.4", 128_000, provider="zai")
    assert stock.model_kwargs["model"] == "glm-5.4" and stock.model_kwargs["provider"] == "zai"
    assert engine.context_length == 128_000 and engine.threshold_tokens == 64_000


# -- per-call telemetry ---------------------------------------------------------------------------

def test_update_from_response_records_api_call_with_latency_and_delegates(bound, store):
    engine, stock = bound
    engine.select_context([user_row("hi"), assistant_row(None)], budget_tokens=200_000)
    usage = hermes_usage(prompt=1234, cached=1000, input_=234, completion=77, reasoning=12)
    engine.update_from_response(usage)
    assert stock.calls[-1] == ("update_from_response", usage)
    assert (engine.last_prompt_tokens, engine.last_completion_tokens, engine.last_total_tokens) == (1234, 77, 1311)
    call = store.api_calls_for(engine._session_row)[0]
    assert (call["cached_tokens"], call["input_tokens"], call["reasoning_tokens"], call["request_messages"]) == (1000, 234, 12, 2)
    assert call["cache_hit_ratio"] == pytest.approx(1000 / 1234)
    assert call["usage_available"] == 1 and call["latency_ms"] is not None and call["latency_ms"] >= 0
    assert engine.get_status()["telemetry"]["api_calls"] == 1


def test_latency_measures_request_to_response_gap(bound):
    engine, _ = bound
    engine.select_context([user_row("hi")])
    time.sleep(0.02)
    engine.update_from_response(hermes_usage())
    assert engine.store.api_calls_for(engine._session_row)[0]["latency_ms"] >= 15.0


def test_latency_is_null_without_select_context_timestamp(bound, store):
    engine, _ = bound
    engine.update_from_response(hermes_usage())
    assert store.api_calls_for(engine._session_row)[0]["latency_ms"] is None


def test_usage_less_response_recorded_and_still_delegated(bound, store):
    engine, stock = bound
    engine.update_from_response({})
    call = store.api_calls_for(engine._session_row)[0]
    assert call["usage_available"] == 0 and call["prompt_tokens"] == 0
    assert stock.calls[-1] == ("update_from_response", {})
    engine.update_from_response(None)  # defensive: non-mapping treated as {}
    assert store.api_calls_for(engine._session_row)[1]["usage_available"] == 0


def test_update_from_response_without_stock_updates_engine_counters(engine):
    engine.update_from_response(hermes_usage(prompt=10, cached=5, input_=5, completion=2, total=12))
    assert (engine.last_prompt_tokens, engine.last_completion_tokens, engine.last_total_tokens) == (10, 2, 12)


# -- compaction verbs ------------------------------------------------------------------------------

def test_compaction_verbs_delegate_to_stock(bound):
    engine, stock = bound
    messages = [user_row("a"), assistant_row(None), user_row("b")]
    assert engine.should_compress_info() == (False, "stock-reason")
    stock.last_prompt_tokens = 200_000
    assert engine.should_compress() is True
    assert engine.should_compress_preflight(messages) is False
    assert engine.should_defer_preflight_to_real_usage(10) is True
    assert engine.has_content_to_compress(messages) is True
    pruned, count = engine.prune_tool_results_only(messages, 1000, cold_cache=True, turn_start=3)
    assert pruned is messages and count == 2 and stock.calls[-1] == ("prune_tool_results_only", True, 3)
    result = engine.compress(messages, current_tokens=150_000, focus_topic="x", force=True, memory_context="mem")
    assert result == [{"role": "system", "content": "summary"}] and engine.compression_count == 1
    assert stock.calls[-1] == ("compress", 150_000, "x", True, "mem")
    assert engine.get_automatic_compaction_status_message(phase="preflight", default_message="d") == "stock:preflight"


# -- turn observation -------------------------------------------------------------------------------

def test_turn_snapshot_records_hashes_loop_warning_and_stamps_calls(bound, store):
    engine, _ = bound
    for _ in range(2):
        engine.select_context([user_row("hi")])
        engine.update_from_response(hermes_usage())
    calls = [tool_call("read_file", {"path": "a.py"}, f"c{i}") for i in range(3)] + [tool_call("terminal", {"command": "ls"}, "c9")]
    messages = [user_row("hi"), assistant_row(calls), user_row("done")]
    engine.on_turn_snapshot(TurnSnapshot(
        messages, hermes_usage(prompt=2000, cached=1900, input_=100), turn_id="t-1", task_id="task-1",
        api_call_count=2, turn_exit_reason="completed",
    ))
    turns = store.turns_for(engine._session_row)
    assert len(turns) == 1
    turn = turns[0]
    assert (turn["turn_id"], turn["task_id"], turn["api_call_count"], turn["message_count"], turn["turn_exit_reason"]) == ("t-1", "task-1", 2, 3, "completed")
    assert (turn["tool_call_count"], turn["repeated_calls"], turn["max_consecutive_run"]) == (4, 2, 3)
    assert turn["loop_warning"] == "consecutive_run,high_repetition"
    expected = [tool_call_hash(c["function"]) for c in calls]
    assert json.loads(turn["tool_hashes"]) == expected
    assert (turn["cached_tokens"], turn["prompt_tokens"]) == (1900, 2000)
    assert [c["turn_row"] for c in store.api_calls_for(engine._session_row)] == [turn["id"], turn["id"]]
    assert [w["kind"] for w in store.warnings_for(engine._session_row)] == ["consecutive_run", "high_repetition"]
    assert engine.get_status()["telemetry"]["turns"] == 1


def test_repeated_sequence_across_turns_flagged(bound, store):
    engine, _ = bound
    calls = [tool_call("terminal", {"command": "ls"}, "c1"), tool_call("read_file", {"path": "x"}, "c2")]
    messages = [user_row("hi"), assistant_row(calls), user_row("done")]
    engine.on_turn_snapshot(TurnSnapshot(messages, hermes_usage(), api_call_count=1))
    engine.on_turn_snapshot(TurnSnapshot(messages, hermes_usage(), api_call_count=1, failed=True))
    first, second = store.turns_for(engine._session_row)
    assert first["sequence_repeated"] == 0 and first["loop_warning"] is None
    assert second["sequence_repeated"] == 1 and second["loop_warning"] == "sequence_repeat" and second["failed"] == 1
    assert [w["kind"] for w in store.warnings_for(engine._session_row)] == ["sequence_repeat"]


def test_turn_without_usage_and_interrupted(bound, store):
    engine, _ = bound
    engine.on_turn_snapshot(TurnSnapshot([user_row("hi")], None, api_call_count=1, interrupted=True, turn_exit_reason="interrupt"))
    turn = store.turns_for(engine._session_row)[0]
    assert turn["interrupted"] == 1 and turn["turn_exit_reason"] == "interrupt" and turn["prompt_tokens"] == 0
    assert turn["tool_call_count"] == 0 and turn["sequence_hash"] is None


# -- session lifecycle -------------------------------------------------------------------------------

def test_session_lifecycle_recorded_and_forwarded(engine, stock, store):
    engine.bind_host(FakeHost(stock))
    engine.update_model("glm-5.4", 128_000, base_url="https://api.z.ai/api/coding/paas/v4", api_key="k",
                        provider="zai", api_mode="chat_completions")
    engine.on_session_start("sess-9", hermes_home="C:/h", platform="desktop", model="glm-5.4",
                            context_length=128_000, conversation_id="conv-1",
                            boundary_reason="compression", old_session_id="sess-8")
    assert stock.session_kwargs["hermes_home"] == "C:/h" and stock.session_kwargs["old_session_id"] == "sess-8"
    row = store.get_session(engine._session_row)
    assert (row["hermes_home"], row["session_id"], row["platform"], row["model"]) == ("C:/h", "sess-9", "desktop", "glm-5.4")
    assert (row["conversation_id"], row["boundary_reason"], row["parent_session_id"]) == ("conv-1", "compression", "sess-8")
    assert row["engine_version"] == __version__ and row["context_length"] == 128_000
    engine.on_session_end("sess-9", [user_row("a"), assistant_row(None)])
    row = store.get_session(engine._session_row)
    assert row["ended_at"] is not None and row["message_count"] == 2
    assert stock.calls[-1] == ("on_session_end", 2)


def test_on_session_reset_forwards_and_clears(engine, stock):
    engine.bind_host(FakeHost(stock))
    engine.on_session_start("s", hermes_home="h")
    engine._turn_seq = 5
    engine.select_context([])
    stock.last_prompt_tokens = engine.last_prompt_tokens = 50
    engine.on_session_reset()
    assert engine.last_prompt_tokens == 0 and engine._turn_seq == 0 and engine._req_started is None
    assert stock.last_prompt_tokens == 0


def test_engine_before_session_uses_unknown_placeholder(engine, store):
    engine.select_context([])
    engine.update_from_response(hermes_usage())
    row = store.session_rows()[0]
    assert row["session_id"] == "(unknown)" and row["hermes_home"] == "(unknown)"


# -- compaction events ------------------------------------------------------------------------------

def test_compaction_events_recorded(bound, store):
    engine, _ = bound

    class Started:
        attempt_id, trigger, approx_tokens, focus_topic = "att-1", "auto", 150_000, None
        messages = (user_row("a"),) * 4

    class Ended:
        started, committed, session_id = Started, True, "sess-1"

    engine.on_compaction_started(Started())
    engine.on_compaction_ended(Ended())
    rows = store._read("SELECT * FROM compactions")
    assert len(rows) == 1
    assert rows[0]["committed"] == 1 and rows[0]["message_count"] == 4 and rows[0]["trigger"] == "auto"
    assert rows[0]["approx_tokens"] == 150_000


# -- cloning / fail-open / status -------------------------------------------------------------------

def test_clone_for_agent_is_independent_and_shares_db(engine, stock):
    engine.bind_host(FakeHost(stock))
    engine.on_session_start("s", hermes_home="h")
    engine.threshold_percent = 0.66
    engine.last_prompt_tokens = 42
    engine.model_thresholds = {"m": 1}
    clone = engine.clone_for_agent()
    assert clone is not engine and isinstance(clone, CacheAwareTelemetryEngine) and clone.name == engine.name
    assert clone.store is not engine.store and clone.store.db_path == engine.store.db_path
    assert clone._stock is None  # the host binds a new stock compressor per agent
    assert clone.last_prompt_tokens == 42 and clone.threshold_percent == 0.66 and clone.model_thresholds == {"m": 1}
    clone.close()


def test_telemetry_failure_is_fail_open(engine, stock):
    class ExplodingStore:
        db_path = "exploded.db"

        def close(self):
            pass

        def __getattr__(self, item):
            raise sqlite3.OperationalError("disk full")

    engine._store = ExplodingStore()
    engine.bind_host(FakeHost(stock))
    engine.on_session_start("s", hermes_home="h")
    assert engine._session_row is None
    engine.select_context([user_row("x")])
    engine.update_from_response(hermes_usage(prompt=500))
    assert stock.last_prompt_tokens == 500 and engine.last_prompt_tokens == 500
    engine.on_turn_snapshot(TurnSnapshot([user_row("x")], None))
    engine.on_compaction_started(type("E", (), {"attempt_id": "a", "messages": ()})())
    engine.on_compaction_ended(type("E", (), {"started": None, "committed": True})())
    engine.on_session_end("s", [])
    assert stock.calls[-1] == ("on_session_end", 0)


def test_get_status_shape(bound):
    engine, _ = bound
    status = engine.get_status()
    assert status["engine"] == ENGINE_NAME and "threshold_tokens" in status and "usage_percent" in status
    assert status["telemetry"]["db"].endswith(".db") and status["telemetry"]["api_calls"] == 0
