"""Session DAG: dead-end branch detection, auditable collapse, deterministic lessons."""

from __future__ import annotations

import json

import pytest

from cache_aware_context.packer.dag_pruner import (
    KIND_LESSON, KIND_TOOL_RESULT, KIND_TURN, SessionDAG, call_signature, failure_reason, is_error_result, lesson_text,
)

ERR = {"output": "Traceback (most recent call last):\n  File x.py, line 3\nKeyError: 'missing'", "error": "KeyError: 'missing'"}


def _failing_turn(dag, name, args, n=3, state=""):
    turn = dag.add_turn(f"fix {name}")
    for i in range(n):
        call = dag.add_tool_call(name, args, call_id=f"call_{name}_{i}")
        dag.add_tool_result(call, json.dumps(ERR), state_hash=state)
    return turn


# -- helpers ------------------------------------------------------------------------------------------

def test_error_detection_and_signatures():
    assert is_error_result(json.dumps(ERR)) and is_error_result('{"success": false, "error": "boom"}')
    assert is_error_result("returned error: exit 1") and is_error_result("Error: something broke")
    assert not is_error_result('{"output": "ok"}') and not is_error_result("") and not is_error_result(None) and not is_error_result("all good")
    assert failure_reason(json.dumps(ERR)) == "KeyError: 'missing'"
    assert failure_reason("Traceback (most recent call last):\n...\nValueError: bad input\n") == "ValueError: bad input"
    assert failure_reason(None) == ""
    assert call_signature("terminal", '{"command": "ls"}') == call_signature("terminal", {"command": "ls"}) == "terminal::" + call_signature("terminal", '{"command":"ls"}').split("::")[1]
    assert call_signature("terminal", '{"command": "ls"}') != call_signature("terminal", '{"command": "pwd"}')
    assert call_signature("read_file", "not json") == "read_file::" + __import__("hashlib").sha1(b"not json").hexdigest()[:8]


# -- detection / collapse ---------------------------------------------------------------------------

def test_dead_end_detected_and_collapsed_auditably():
    dag = SessionDAG()
    turn = _failing_turn(dag, "terminal", {"command": "pytest -q"})
    dead_ends = dag.detect_dead_ends()
    assert len(dead_ends) == 1
    dead_end = dead_ends[0]
    assert dead_end.turn_id == turn.node_id and dead_end.attempts == 3 and len(dead_end.node_ids) == 6
    assert len(dead_end.signatures) == 1 and dead_end.reason == "KeyError: 'missing'" and dead_end.tokens > 0
    before_tokens = sum(n.token_cost for n in dag.nodes.values())
    lesson = dag.collapse(dead_end)
    assert lesson.pruned_count == 6 and lesson.original_ids == dead_end.node_ids and lesson.tokens_saved == dead_end.tokens
    assert lesson.text == lesson_text(lesson.attempted, dead_end.reason, 6)
    assert "terminal::" in lesson.text and "x3" in lesson.text and "KeyError: 'missing'" in lesson.text and "Do not repeat" in lesson.text
    assert all(dag.nodes[n].pruned and dag.nodes[n].pruned_by == turn.node_id for n in dead_end.node_ids)
    assert dag.pruned_token_count() == dead_end.tokens == before_tokens - sum(n.token_cost for n in dag.nodes.values() if not n.pruned)
    audit = dag.audit()
    assert audit["pruned"] == 6 and audit["lessons"][0]["original_ids"] == list(dead_end.node_ids)
    blocks = dag.dynamic_blocks()
    assert all(b.kind != KIND_TOOL_RESULT for b in blocks) and any(b.kind == KIND_LESSON for b in blocks)
    assert dag.detect_dead_ends() == []  # already pruned


def test_different_state_hashes_are_not_a_dead_end():
    dag = SessionDAG()
    turn = dag.add_turn("fix")
    for i in range(4):
        call = dag.add_tool_call("terminal", {"command": f"cmd{i}"}, call_id=f"c{i}")
        dag.add_tool_result(call, json.dumps(ERR), state_hash=f"git-{i}")  # state advanced each time
    assert dag.detect_dead_ends() == []


def test_single_error_or_eventual_success_rules():
    dag = SessionDAG()
    turn = dag.add_turn("fix")
    call = dag.add_tool_call("terminal", {"command": "ls"}, call_id="c0")
    dag.add_tool_result(call, json.dumps(ERR))
    assert dag.detect_dead_ends() == []  # one failure is not a dead end (min_run=2)
    call = dag.add_tool_call("terminal", {"command": "ls"}, call_id="c1")
    dag.add_tool_result(call, json.dumps(ERR))
    call = dag.add_tool_call("terminal", {"command": "ls -la"}, call_id="c2")
    dag.add_tool_result(call, json.dumps({"output": "ok"}))  # eventually succeeded
    dead_ends = dag.detect_dead_ends()
    assert len(dead_ends) == 1 and dead_ends[0].attempts == 2  # the failed attempts were still useless
    assert dag.nodes[call.node_id].status == "ok" and not dag.nodes[call.node_id].pruned


def test_prune_dead_ends_across_turns_and_determinism():
    def build():
        dag = SessionDAG(min_run=2)
        _failing_turn(dag, "terminal", {"command": "a"}, n=2)
        ok = dag.add_turn("works")
        call = dag.add_tool_call("read_file", {"path": "x"}, call_id="ok0")
        dag.add_tool_result(call, json.dumps({"output": "fine"}))
        _failing_turn(dag, "edit", {"path": "y"}, n=4, state="s1")
        return dag
    dag_a, dag_b = build(), build()
    lessons_a, lessons_b = dag_a.prune_dead_ends(), dag_b.prune_dead_ends()
    assert [l.lesson_id for l in lessons_a] == [l.lesson_id for l in lessons_b] and lessons_a[0].text == lessons_b[0].text
    assert [l.pruned_count for l in lessons_a] == [4, 8] and lessons_a[1].tokens_saved > lessons_a[0].tokens_saved
    assert dag_a.audit() == dag_b.audit()
    assert sum(1 for n in dag_a.nodes.values() if n.kind == KIND_TURN) == 3


def test_turn_parent_links():
    dag = SessionDAG()
    t1 = dag.add_turn("one")
    t2 = dag.add_turn("two")
    assert t1.parent_id is None and t2.parent_id == t1.node_id and dag.children[t1.node_id] == [t2.node_id]
    assert dag.turns() == [t1, t2] and dag.results_of(t1.node_id) == []
    assert dag.nodes[t1.node_id].as_dict()["kind"] == KIND_TURN
