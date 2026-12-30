"""Loop guardrail: deterministic triggers, steering message, telemetry logging (fail-open)."""

from __future__ import annotations

import pytest

from cache_aware_context.packer.guardrail import (
    KIND_CONSECUTIVE, KIND_CYCLE, GuardrailConfig, GuardrailDecision, LoopGuardrail, detect_cycle_tail, record_intervention,
)
from cache_aware_context.telemetry.store import TelemetryStore


def call(name, **args):
    return {"id": f"call_{name}_{len(args)}_{abs(hash(tuple(sorted(args.items())))) % 1000}", "type": "function",
            "function": {"name": name, "arguments": '{"' + '","'.join(f'{k}":"{v}"' for k, v in args.items()) + '"}'}}


# -- cycle detection ---------------------------------------------------------------------------------

def test_detect_cycle_tail_unit():
    assert detect_cycle_tail(["a", "b", "a", "b", "a", "b"], max_period=4, min_repeats=2) == (2, 3)
    assert detect_cycle_tail(["a", "b", "c", "a", "b", "c", "a", "b", "c"], max_period=4, min_repeats=2) == (3, 3)
    assert detect_cycle_tail(["x", "y", "a", "b", "a", "b"], max_period=4, min_repeats=1) == (2, 2)
    assert detect_cycle_tail(["a", "b", "a", "b"], max_period=4, min_repeats=2) is None  # only 2 repeats
    assert detect_cycle_tail(["a", "a", "a", "a", "a", "a"], max_period=4, min_repeats=2) is None  # period-1 is the consecutive rule
    assert detect_cycle_tail([], max_period=4, min_repeats=2) is None


# -- guardrail ---------------------------------------------------------------------------------------

def test_consecutive_identical_calls_trigger():
    guard = LoopGuardrail()
    calls = [call("terminal", command="ls")] * 3
    decision = guard.evaluate(calls)
    assert decision.triggered and decision.kind == KIND_CONSECUTIVE and "terminal" in decision.detail
    assert decision.message.startswith("Loop guardrail: the tool call `terminal` was repeated 3 times") and "ask the user" in decision.message
    assert decision.steering_block is not None and decision.steering_block.pinned and decision.steering_block.kind == "guardrail"
    assert guard.evaluate(calls[:2]).triggered is False  # below threshold
    assert guard.evaluate([call("terminal", command="ls"), call("terminal", command="pwd"), call("terminal", command="ls")]).triggered is False


def test_cycle_repeats_trigger():
    guard = LoopGuardrail()
    calls = [call("terminal", command="ls"), call("read_file", path="x")] * 3
    decision = guard.evaluate(calls)
    assert decision.triggered and decision.kind == KIND_CYCLE and "period" not in decision.detail
    assert "terminal-read_file" in decision.message and "repeated 3 times" in decision.message
    assert guard.evaluate([call("terminal", command="ls"), call("read_file", path="x")]).triggered is False


def test_no_trigger_on_normal_or_empty_sequences():
    guard = LoopGuardrail()
    assert guard.evaluate([]) == GuardrailDecision(False) and not guard.evaluate([]).triggered
    varied = [call("terminal", command=f"cmd{i}") for i in range(6)] + [call("read_file", path=f"p{i}") for i in range(3)]
    assert not guard.evaluate(varied).triggered
    assert not guard.evaluate(["not a dict", None, 3]).triggered  # malformed rows are ignored


def test_thresholds_are_configurable_and_deterministic():
    strict = LoopGuardrail(GuardrailConfig(max_consecutive_same_call=2))
    assert strict.evaluate([call("terminal", command="ls")] * 2).triggered
    relaxed = LoopGuardrail(GuardrailConfig(max_consecutive_same_call=5, max_cycle_repeats=5))
    assert not relaxed.evaluate([call("terminal", command="ls")] * 4).triggered
    a, b = LoopGuardrail().evaluate([call("terminal", command="ls")] * 4), LoopGuardrail().evaluate([call("terminal", command="ls")] * 4)
    assert a == b and a.steering_block.block_id == b.steering_block.block_id and a.message == b.message


# -- telemetry ---------------------------------------------------------------------------------------

def test_record_intervention_writes_row_and_is_fail_open(tmp_path):
    with TelemetryStore(tmp_path / "t.db") as store:
        row = store.upsert_session(hermes_home="h", session_id="s", model="m", now=1.0)
        decision = LoopGuardrail().evaluate([call("terminal", command="ls")] * 3)
        assert record_intervention(store, row, decision) == 1
        assert record_intervention(store, row, GuardrailDecision(False)) is None  # nothing to log
        assert record_intervention(None, row, decision) is None and record_intervention(store, None, decision) is None
        rows = store.guardrail_rows(row)
        assert len(rows) == 1 and rows[0]["kind"] == KIND_CONSECUTIVE and rows[0]["message"] == decision.message and rows[0]["turn_row"] is None
        store.read_only = True
        assert record_intervention(store, row, decision) is None  # swallowed: telemetry never raises into the loop
        assert len(store.guardrail_rows(row)) == 1
        store.read_only = False
