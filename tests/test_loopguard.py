"""Deterministic tool-call hashing and loop analysis."""

from __future__ import annotations

import json
from collections.abc import Mapping
from types import MappingProxyType

import pytest

from cache_aware_context.telemetry.loopguard import (
    CONSECUTIVE_RUN_THRESHOLD, HASH_PREFIX_LEN, SEQUENCE_HASH_LEN, WARNING_CONSECUTIVE_RUN,
    WARNING_HIGH_REPETITION, analyze_sequence, canonical_json, hashes_from_messages, sequence_hash_of,
    tool_call_hash,
)
from conftest import assistant_row, freeze, tool_call, user_row


def _flat(name, arguments):
    return {"function": {"name": name, "arguments": arguments}}


def test_hash_is_deterministic_16_hex_and_key_order_independent():
    a = tool_call_hash(_flat("read_file", '{"path": "a.py", "offset": 1}'))
    b = tool_call_hash(_flat("read_file", '{"offset": 1, "path": "a.py"}'))
    assert a == b and len(a) == HASH_PREFIX_LEN and int(a, 16) >= 0


def test_hash_string_and_parsed_arguments_equivalent():
    assert tool_call_hash(_flat("terminal", '{"command": "ls"}')) == tool_call_hash(_flat("terminal", {"command": "ls"}))


def test_hash_distinguishes_name_and_args_and_ignores_runtime_ids():
    assert tool_call_hash(_flat("terminal", '{"command":"ls"}')) != tool_call_hash(_flat("terminal", '{"command":"pwd"}'))
    assert tool_call_hash(_flat("terminal", '{"command":"ls"}')) != tool_call_hash(_flat("shell", '{"command":"ls"}'))
    assert tool_call_hash({"id": "c1", **_flat("terminal", '{"command":"ls"}')}) == tool_call_hash({"id": "c2", **_flat("terminal", '{"command":"ls"}')})


def test_hash_accepts_flat_provider_shape_and_rejects_nameless():
    assert tool_call_hash({"name": "terminal", "arguments": '{"command":"ls"}'}) == tool_call_hash(_flat("terminal", '{"command":"ls"}'))
    assert tool_call_hash({"name": "terminal", "parameters": {"command": "ls"}}) == tool_call_hash(_flat("terminal", {"command": "ls"}))
    assert tool_call_hash({"function": {"arguments": "{}"}}) is None
    assert tool_call_hash({}) is None


def test_malformed_arguments_hash_stably():
    assert tool_call_hash(_flat("x", "not json")) == tool_call_hash(_flat("x", "not json"))
    assert tool_call_hash(_flat("x", "not json")) != tool_call_hash(_flat("x", "{}"))
    assert tool_call_hash(_flat("x", "")) == tool_call_hash(_flat("x", {}))


def test_canonical_json_sorts_nested_keys():
    assert canonical_json({"b": 1, "a": {"d": [1, 2], "c": None}}) == '{"a":{"c":null,"d":[1,2]},"b":1}'


def test_hashes_from_messages_only_assistant_tool_calls_in_order():
    rows = [
        user_row("hi"),
        assistant_row([tool_call("a", {"x": 1}, "c1"), tool_call("b", {}, "c2")]),
        {"role": "tool", "tool_call_id": "c1", "content": "out"},
        assistant_row(None),
        assistant_row([tool_call("c", {}, "c3")]),
    ]
    hashes = hashes_from_messages(rows)
    assert len(hashes) == 3
    assert hashes == [tool_call_hash(c["function"]) for c in (rows[1]["tool_calls"] + rows[4]["tool_calls"])]


def test_hashes_from_frozen_snapshot_rows():
    rows = [freeze(user_row("hi")), freeze(assistant_row([tool_call("a", {"x": 1})]))]
    assert isinstance(rows[1], Mapping) and isinstance(rows[1]["tool_calls"], tuple)
    assert len(hashes_from_messages(rows)) == 1
    assert hashes_from_messages(iter([])) == []


def test_analyze_sequence_flags_consecutive_run():
    h = ["a", "a", "b", "b", "b", "b"]
    result = analyze_sequence(h)
    assert result.max_consecutive_run == 4 and result.repeated_calls == 4
    assert result.warning_kinds == (WARNING_CONSECUTIVE_RUN, WARNING_HIGH_REPETITION)  # run 4; 4/6 >= 0.5
    assert json.loads(dict(result.warnings)[WARNING_CONSECUTIVE_RUN]) == {"run": 4}


def test_analyze_sequence_flags_high_repetition():
    h = ["a", "b", "a", "b", "a"]
    result = analyze_sequence(h)
    assert result.max_consecutive_run == 1 and result.repeated_calls == 3
    assert result.warning_kinds == (WARNING_HIGH_REPETITION,)


def test_analyze_sequence_no_warnings_for_diverse_or_short_sequences():
    assert analyze_sequence(["a", "b", "c", "d"]).warnings == ()
    assert analyze_sequence(["a", "a"]).warnings == ()  # run 2 < threshold 3; too short for the rate rule
    assert analyze_sequence([]).tool_call_count == 0 and analyze_sequence([]).sequence_hash is None
    assert CONSECUTIVE_RUN_THRESHOLD == 3


def test_sequence_hash_is_order_sensitive_and_32_hex():
    assert sequence_hash_of(["a", "b"]) == sequence_hash_of(["a", "b"])
    assert sequence_hash_of(["a", "b"]) != sequence_hash_of(["b", "a"])
    assert sequence_hash_of([]) is None and len(sequence_hash_of(["a"])) == SEQUENCE_HASH_LEN


def test_analyze_sequence_custom_thresholds():
    result = analyze_sequence(["x", "x"], consecutive_threshold=2, repetition_threshold=0.1, min_calls_for_rate=2)
    assert result.warning_kinds == (WARNING_CONSECUTIVE_RUN, WARNING_HIGH_REPETITION)
    assert result.repetition_rate == pytest.approx(0.5)


def test_mappingproxytype_rows_supported():
    row = MappingProxyType({"role": "assistant", "tool_calls": (MappingProxyType({"function": MappingProxyType({"name": "t", "arguments": "{}"})}),)})
    assert isinstance(row, Mapping) and len(hashes_from_messages([row])) == 1
