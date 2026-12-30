"""Unified CacheAwareContextEngine: fail-safe select_context, zero Zone A mutation, DAG pruning, guardrail,
knapsack stubbing, optional retrieval, telemetry rows."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from cache_aware_context.plugin.cache_aware_engine import ENGINE_NAME_FULL, PRUNED_CONTEXT_STUB, PRUNED_TOOL_STUB, CacheAwareContextEngine, _message_cost
from cache_aware_context.plugin.engine import CacheAwareTelemetryEngine
from conftest import hermes_usage

SYSTEM = "You are Hermes. Follow the project rules exactly."
ERR = json.dumps({"output": "Traceback (most recent call last):\n  File x.py, line 3\nKeyError: 'missing'", "error": "KeyError: 'missing'"})
OK = json.dumps({"output": "fine"})


def tool_call(name, args, call_id):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def big_assistant(i, n=1200):
    return {"role": "assistant", "content": f"step {i}: " + "lorem ipsum " * (n // 12)}


def build(tmp_path, **kw) -> CacheAwareContextEngine:
    context_length = kw.pop("context_length", 200_000)
    engine = CacheAwareContextEngine(tmp_path / "telemetry.db", reserve_tokens=0, **kw)
    engine.context_length = context_length
    engine.threshold_tokens = int(context_length * 0.75)
    engine.on_session_start("sess-1", hermes_home=str(tmp_path), platform="cli", model="glm-5.4")
    return engine


def dead_end_request(commands=("pytest -q", "pytest -q -x", "pytest tests/x")):
    """Three DIFFERENT failing commands (dead end for the DAG, no identical-call loop for the guardrail)."""
    rows = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "fix the failing test"}]
    for i, command in enumerate(commands, start=1):
        rows += [{"role": "assistant", "content": None, "tool_calls": [tool_call("terminal", {"command": command}, f"c{i}")]},
                 {"role": "tool", "tool_call_id": f"c{i}", "content": ERR}]
    rows += [{"role": "assistant", "content": "still failing"}, {"role": "user", "content": "try a different approach"}]
    return rows


# -- identity / fail-safe -------------------------------------------------------------------------------

def test_engine_identity_and_clone(tmp_path):
    engine = build(tmp_path)
    assert engine.name == ENGINE_NAME_FULL == "cache-aware-context" and isinstance(engine, CacheAwareTelemetryEngine)
    clone = engine.clone_for_agent()
    assert isinstance(clone, CacheAwareContextEngine) and clone.name == ENGINE_NAME_FULL and clone._guardrail.config == engine._guardrail.config
    assert clone.store.db_path == engine.store.db_path
    engine.close()


@pytest.mark.parametrize("bad", [None, "text", 42, [], [1, 2], [{"role": "user"}, "x"]])
def test_malformed_requests_return_none(tmp_path, bad):
    engine = build(tmp_path)
    assert engine.select_context(bad) is None
    assert engine._last_error is None


def test_exception_inside_packing_falls_back_to_none(tmp_path, monkeypatch):
    engine = build(tmp_path)
    monkeypatch.setattr(engine, "_pack", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert engine.select_context(dead_end_request()) is None
    assert engine._last_error == "RuntimeError('boom')"
    assert engine.get_status()["packer"]["last_error"] == "RuntimeError('boom')"


# -- Zone A invariants --------------------------------------------------------------------------------

def test_returns_none_when_nothing_to_do_and_locks_prefix(tmp_path):
    engine = build(tmp_path)
    request = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}, {"role": "user", "content": "list files"}]
    assert engine.select_context(request) is None
    status = engine.get_status()["packer"]
    assert status["prefix_locked"] is True and len(status["prefix_fingerprint"]) == 16 and status["packs"] == 0
    assert engine.store.pack_rows(engine._session_row) == []
    engine.close()


def test_prefix_bytes_identical_across_turns(tmp_path):
    engine = build(tmp_path)
    history = [{"role": "system", "content": SYSTEM}, {"role": "system", "content": "Repo map: a.py, b.py"}]
    fingerprints = set()
    for turn in range(12):
        history += [{"role": "user", "content": f"question {turn} " + "x" * (turn * 300)}, {"role": "assistant", "content": f"answer {turn} " + "y" * (turn * 300)}]
        out = engine.select_context(list(history))
        out = history if out is None else out
        assert out[0] is history[0] and out[1] is history[1]  # the SAME objects, untouched
        fingerprints.add(engine._prefix.fingerprint)
    assert len(fingerprints) == 1 and engine._prefix.generation == 0 and engine._prefix.resets == 0
    engine.close()


def test_host_changed_system_prompt_triggers_controlled_reset(tmp_path):
    engine = build(tmp_path)
    engine.select_context([{"role": "system", "content": SYSTEM}, {"role": "user", "content": "a"}])
    first = engine._prefix.fingerprint
    engine.select_context([{"role": "system", "content": SYSTEM + " (updated)"}, {"role": "user", "content": "b"}])
    assert engine._prefix.generation == 1 and engine._prefix.resets == 1 and engine._prefix.fingerprint != first
    engine.close()


# -- DAG pruning --------------------------------------------------------------------------------------

def test_dead_end_outputs_are_stubbed_only_in_the_suffix(tmp_path):
    engine = build(tmp_path)
    request = dead_end_request()
    before = sum(_message_cost(m) for m in request)
    out = engine.select_context(request)
    assert isinstance(out, list) and len(out) == len(request) and out[0] is request[0]
    assert [m["role"] for m in out] == [m["role"] for m in out]
    stubs = [m for m in out if m["role"] == "tool"]
    assert all(m["tool_call_id"] for m in stubs) and PRUNED_TOOL_STUB in {m["content"] for m in stubs}
    lesson = [m for m in stubs if "Lesson learned" in m["content"]]
    assert len(lesson) == 1 and "terminal::" in lesson[0]["content"] and "KeyError: 'missing'" in lesson[0]["content"] and lesson[0]["tool_call_id"] == "c3"
    assert sum(_message_cost(m) for m in out) < before
    rows = engine.store.pack_rows(engine._session_row)
    assert len(rows) == 1 and rows[0]["method"] == "dag" and rows[0]["guardrail_kind"] is None and rows[0]["dynamic_tokens"] < before
    assert out[-1] is request[-1] and not any("Loop guardrail" in str(m.get("content")) for m in out)
    # second pass over the already-packed request: nothing new -> None, no extra pack row, DAG not polluted by stubs
    assert engine.select_context(out) is None and len(engine.store.pack_rows(engine._session_row)) == 1
    assert sum(1 for n in engine._dag.nodes.values() if n.kind == "tool_result") == 3
    engine.close()


def test_guardrail_steering_before_last_user_message_and_logged(tmp_path):
    engine = build(tmp_path)
    request = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "run it"},
        {"role": "assistant", "content": None, "tool_calls": [tool_call("terminal", {"command": "ls"}, f"c{i}") for i in range(3)]},
        {"role": "tool", "tool_call_id": "c0", "content": OK}, {"role": "tool", "tool_call_id": "c1", "content": OK}, {"role": "tool", "tool_call_id": "c2", "content": OK},
        {"role": "user", "content": "continue"},
    ]
    out = engine.select_context(request)
    assert isinstance(out, list) and out[0] is request[0] and out[-1] is request[-1]
    assert out[-2]["role"] == "system" and out[-2]["content"].startswith("Loop guardrail: the tool call `terminal` was repeated 3 times")
    rows = engine.store.pack_rows(engine._session_row)
    assert rows[0]["guardrail_kind"] == "consecutive_run" and len(engine.store.guardrail_rows(engine._session_row)) == 1
    assert engine.get_status()["packer"]["interventions"] == 1
    engine.close()


def test_guardrail_defers_when_request_does_not_end_with_user(tmp_path):
    engine = build(tmp_path)
    request = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "run it"},
        {"role": "assistant", "content": None, "tool_calls": [tool_call("terminal", {"command": "ls"}, f"c{i}") for i in range(3)]},
        {"role": "tool", "tool_call_id": "c0", "content": OK}, {"role": "tool", "tool_call_id": "c1", "content": OK}, {"role": "tool", "tool_call_id": "c2", "content": OK},
    ]
    assert engine.select_context(request) is None
    assert engine._last_decision.triggered and engine._interventions == 0  # detected, but no invalid injection
    engine.close()


# -- knapsack -----------------------------------------------------------------------------------------

def test_knapsack_stubs_old_context_when_over_budget(tmp_path):
    engine = build(tmp_path, context_length=4_000)  # budget = 3000
    history = [{"role": "system", "content": SYSTEM}]
    for i in range(6):
        history += [{"role": "user", "content": f"old question {i} " + "x" * 900}, big_assistant(i)]
    history.append({"role": "user", "content": "the newest question"})
    out = engine.select_context(history)
    assert isinstance(out, list) and len(out) == len(history) and out[0] is history[0] and out[-1] is history[-1]
    stubbed = [m for m in out if m["content"] == PRUNED_CONTEXT_STUB]
    assert stubbed and all(m is not history[-1] for m in stubbed) and stubbed[0]["role"] == "user"
    assert sum(_message_cost(m) for m in out) <= 3_000
    assert out[1]["content"] == PRUNED_CONTEXT_STUB and "newest question" in out[-1]["content"]  # oldest dropped first
    row = engine.store.pack_rows(engine._session_row)[0]
    assert row["method"] == "knapsack-dp" and row["dropped_count"] == len(stubbed) and row["budget_tokens"] == 3_000
    engine.close()


def test_assistant_tool_call_rows_are_never_stubbed(tmp_path):
    engine = build(tmp_path, context_length=3_000)  # budget 2250 tokens (~4 chars each); history ~4000
    history = [{"role": "system", "content": SYSTEM}]
    for i in range(4):
        history += [{"role": "user", "content": f"q{i} " + "x" * 2000},
                    {"role": "assistant", "content": None, "tool_calls": [tool_call("read_file", {"path": f"f{i}"}, f"k{i}")]},
                    {"role": "tool", "tool_call_id": f"k{i}", "content": "z" * 2000}]
    history.append({"role": "user", "content": "again"})
    out = engine.select_context(history)
    assert isinstance(out, list)
    assistants = [m for m in out if m["role"] == "assistant"]
    assert assistants == [m for m in history if m["role"] == "assistant"]  # identical objects, tool_calls intact
    assert sum(_message_cost(m) for m in out) <= 2_250
    assert out[-1] is history[-1]
    engine.close()


# -- optional retrieval -------------------------------------------------------------------------------

class _Hit:
    def __init__(self, text, score):
        self.chunk = SimpleNamespace(text=text, path="notes.md", start_line=1)
        self.score = score


class _Hybrid:
    def __init__(self, hits):
        self.hits, self.queries = hits, []

    def search(self, query, k):
        self.queries.append(query)
        return self.hits


def test_hybrid_retrieval_injects_memory_block(tmp_path):
    hybrid = _Hybrid([_Hit("Reciprocal rank fusion combines lexical and dense rankings.", 0.9)])
    engine = build(tmp_path, hybrid=hybrid)
    request = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "how does rrf work?"}]
    out = engine.select_context(request)
    assert isinstance(out, list) and out[0] is request[0] and out[-1] is request[-1]
    assert out[1]["role"] == "system" and out[1]["content"].startswith("<cache-aware-memory>") and "Reciprocal rank fusion" in out[1]["content"]
    assert hybrid.queries == ["how does rrf work?"]
    assert engine.store.pack_rows(engine._session_row)[0]["method"] == "retrieval"
    engine.close()


def test_retrieval_errors_are_swallowed(tmp_path):
    class Broken:
        def search(self, q, k):
            raise RuntimeError("index locked")
    engine = build(tmp_path, hybrid=Broken())
    request = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "hello"}]
    assert engine.select_context(request) is None and engine._last_error is None
    engine.close()


# -- lifecycle / telemetry inherited -----------------------------------------------------------------

def test_compaction_commit_resets_dag_but_keeps_prefix(tmp_path):
    engine = build(tmp_path)
    engine.select_context(dead_end_request())
    assert engine._dag.nodes and engine._prefix.locked
    engine.on_compaction_ended(SimpleNamespace(committed=True, started=SimpleNamespace(attempt_id="a1"), session_id="sess-1"))
    assert not engine._dag.nodes and engine._prefix.locked and engine.store.pack_rows(engine._session_row)
    engine.on_session_reset()
    assert not engine._prefix.locked
    engine.close()


def test_phase1_telemetry_still_recorded(tmp_path):
    engine = build(tmp_path)
    request = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "hi"}]
    engine.select_context(request)
    engine.update_from_response(hermes_usage(prompt=1000, cached=900, input_=100))
    calls = engine.store.session_metrics_rows(engine._session_row) if hasattr(engine.store, "session_metrics_rows") else None
    import sqlite3
    conn = sqlite3.connect(engine.store.db_path)
    assert conn.execute("SELECT cached_tokens, prompt_tokens FROM api_calls").fetchone() == (900, 1000)
    conn.close()
    status = engine.get_status()
    assert status["engine"] == ENGINE_NAME_FULL and status["telemetry"]["api_calls"] == 1 and "packer" in status
    engine.close()
