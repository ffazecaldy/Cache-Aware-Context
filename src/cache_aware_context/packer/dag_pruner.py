"""Auditable session DAG with dead-end branch pruning.

Turns and tool-call chains are modelled as a light DAG: a **turn** node (user message) is the parent of the
**tool_call** nodes the assistant issued for it, and every tool result is a child of its call. Nodes carry an
ordered ``signature`` (tool name + arguments hash), a ``status`` (ok / error), an optional ``state_hash``
(git head / error-state fingerprint at the time) and the ``text`` that would be re-sent to the model.

A **dead-end branch** is a run of >= ``min_run`` consecutive *error* results inside one turn that did not
advance state (the state hash is unchanged or unknown). ``collapse()`` marks the branch's nodes as pruned
(they are evicted from the dynamic suffix) and replaces them with one deterministic **Lesson-Learned node**
that records what was attempted, why it failed, how many turns were pruned and the original node ids —
so the decision stays auditable and the traceback bloat leaves the prompt without touching Zone A.

Pure, deterministic, standard library only.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from .prefix_packer import Block, estimate_tokens

KIND_TURN = "turn"
KIND_TOOL_CALL = "tool_call"
KIND_TOOL_RESULT = "tool_result"
KIND_LESSON = "lesson"

_TRACEBACK = re.compile(r"Traceback \(most recent call last\)")
_ERROR_LINE = re.compile(r"^(?:\w*Error|Exception)\b.*$", re.MULTILINE)


def canonical_arguments(raw: object) -> str:
    """Canonical JSON for a tool call's ``arguments`` (dict or JSON string); unparseable text is kept verbatim."""
    if isinstance(raw, Mapping):
        return json.dumps(raw, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.startswith("{"):
            try:
                return json.dumps(json.loads(stripped), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            except ValueError:
                return stripped
        return stripped
    return "" if raw is None else str(raw)


def call_signature(name: str, arguments: object) -> str:
    """``name::<sha1-8 of canonical arguments>`` — the auditable signature of one tool call."""
    digest = hashlib.sha1(canonical_arguments(arguments).encode("utf-8", "surrogatepass")).hexdigest()[:8]
    return f"{name or 'unknown'}::{digest}"


def is_error_result(content: object) -> bool:
    """Deterministic heuristic over a tool result payload (Hermes tool rows carry JSON strings)."""
    if not isinstance(content, str) or not content.strip():
        return False
    text = content.strip()
    if text.startswith("{"):
        try:
            payload = json.loads(text)
        except ValueError:
            payload = None
        if isinstance(payload, dict):
            if payload.get("error") or payload.get("success") is False:
                return True
            status = str(payload.get("status", "")).lower()
            if status in ("error", "failed", "failure"):
                return True
            if "output" in payload or "result" in payload or "success" in payload:
                return False
    return bool(_TRACEBACK.search(text)) or bool(_ERROR_LINE.search(text)) or text.lower().startswith(("error:", "returned error"))


def failure_reason(content: object, *, limit: int = 160) -> str:
    """One-line excerpt of the failure: the JSON ``error`` field, the last ``Error`` line, or the head."""
    if not isinstance(content, str):
        return ""
    text = content.strip()
    if text.startswith("{"):
        try:
            payload = json.loads(text)
            if isinstance(payload, dict):
                err = payload.get("error") or payload.get("message")
                if err:
                    return " ".join(str(err).split())[:limit]
                out = payload.get("output")
                if isinstance(out, str) and _TRACEBACK.search(out):
                    text = out
        except ValueError:
            pass
    lines = _ERROR_LINE.findall(text)
    excerpt = lines[-1] if lines else (text.splitlines()[0] if text else "")
    return " ".join(excerpt.split())[:limit]


@dataclass(slots=True)
class Node:
    node_id: str
    kind: str
    parent_id: str | None
    order: int
    signature: str = ""
    status: str = "ok"
    reason: str = ""
    text: str = ""
    token_cost: int = 0
    state_hash: str = ""
    call_id: str | None = None  # tool_result -> its tool_call node
    pruned: bool = False
    pruned_by: str | None = None

    def __post_init__(self) -> None:
        if not self.token_cost and self.text:
            self.token_cost = estimate_tokens(self.text)

    def as_dict(self) -> dict:
        return {
            "node_id": self.node_id, "kind": self.kind, "parent_id": self.parent_id, "order": self.order,
            "signature": self.signature, "status": self.status, "reason": self.reason, "token_cost": self.token_cost,
            "state_hash": self.state_hash, "pruned": self.pruned, "pruned_by": self.pruned_by,
        }


@dataclass(frozen=True, slots=True)
class DeadEnd:
    turn_id: str
    node_ids: tuple[str, ...]       # tool_call + tool_result nodes, in order
    signatures: tuple[str, ...]     # distinct call signatures attempted
    reason: str                     # failure excerpt (most common / last)
    tokens: int

    @property
    def attempts(self) -> int:
        return len(self.node_ids) // 2


@dataclass(slots=True)
class LessonNode:
    lesson_id: str
    turn_id: str
    order: int
    attempted: tuple[tuple[str, int], ...]  # (signature, count)
    reason: str
    pruned_count: int
    original_ids: tuple[str, ...]
    tokens_saved: int
    text: str = ""

    def as_dict(self) -> dict:
        return {
            "lesson_id": self.lesson_id, "turn_id": self.turn_id, "attempted": [list(a) for a in self.attempted],
            "reason": self.reason, "pruned_count": self.pruned_count, "original_ids": list(self.original_ids),
            "tokens_saved": self.tokens_saved, "text": self.text,
        }

    def to_block(self) -> Block:
        return Block(block_id=self.lesson_id, text=self.text, utility=0.5, order=self.order, kind=KIND_LESSON)


def lesson_text(attempted: Sequence[tuple[str, int]], reason: str, pruned_count: int) -> str:
    attempts = ", ".join(f"`{sig}`" + (f" x{count}" if count > 1 else "") for sig, count in attempted)
    return (f"Lesson learned (dead-end branch, {pruned_count // 2} failed tool attempts): {attempts} -> {reason}. "
            f"Do not repeat these calls; try a different approach or ask the user.")


class SessionDAG:
    """Turn → tool_call → tool_result graph with dead-end detection and auditable collapse."""

    def __init__(self, *, min_run: int = 2):
        self.min_run = max(1, int(min_run))
        self.nodes: dict[str, Node] = {}
        self.children: dict[str, list[str]] = {}
        self.lessons: list[LessonNode] = []
        self._order = 0
        self._current_turn: str | None = None
        self._counters: dict[str, int] = {}

    # -- construction -------------------------------------------------------------------------

    def _next(self, prefix: str) -> str:
        self._counters[prefix] = self._counters.get(prefix, 0) + 1
        return f"{prefix}-{self._counters[prefix]}"

    def add_turn(self, text: str, *, token_cost: int = 0, state_hash: str = "") -> Node:
        node = Node(self._next("turn"), KIND_TURN, self._current_turn, self._next_order(), text=text,
                    token_cost=token_cost or estimate_tokens(text), state_hash=state_hash)
        self.nodes[node.node_id] = node
        if node.parent_id:
            self.children.setdefault(node.parent_id, []).append(node.node_id)
        self._current_turn = node.node_id
        return node

    def add_tool_call(self, name: str, arguments: object, *, call_id: str | None = None, text: str = "") -> Node:
        parent = self._current_turn
        node = Node(self._next("call"), KIND_TOOL_CALL, parent, self._next_order(), signature=call_signature(name, arguments),
                    text=text, call_id=call_id)
        self.nodes[node.node_id] = node
        self.children.setdefault(parent or "", []).append(node.node_id)
        return node

    def add_tool_result(self, call: Node | str, content: object, *, state_hash: str = "") -> Node:
        call_node = self.nodes[call] if isinstance(call, str) else call
        text = content if isinstance(content, str) else json.dumps(content, default=str)
        error = is_error_result(content)
        node = Node(self._next("result"), KIND_TOOL_RESULT, call_node.node_id, self._next_order(), signature=call_node.signature,
                    status="error" if error else "ok", reason=failure_reason(content) if error else "", text=text,
                    state_hash=state_hash, call_id=call_node.node_id)
        self.nodes[node.node_id] = node
        self.children.setdefault(call_node.node_id, []).append(node.node_id)
        return node

    def _next_order(self) -> int:
        self._order += 1
        return self._order

    # -- queries ------------------------------------------------------------------------------

    def turns(self) -> list[Node]:
        return sorted((n for n in self.nodes.values() if n.kind == KIND_TURN), key=lambda n: n.order)

    def results_of(self, turn_id: str) -> list[Node]:
        call_ids = self.children.get(turn_id, [])
        out = [self.nodes[r] for c in call_ids for r in self.children.get(c, [])]
        return sorted(out, key=lambda n: n.order)

    # -- dead ends ----------------------------------------------------------------------------

    def detect_dead_ends(self) -> list[DeadEnd]:
        """Runs of >= ``min_run`` consecutive error results within a turn whose state did not advance."""
        dead_ends: list[DeadEnd] = []
        for turn in self.turns():
            run: list[Node] = []
            for result in self.results_of(turn.node_id):
                if result.status == "error" and not result.pruned:
                    run.append(result)
                    continue
                dead_end = self._close_run(turn, run)
                if dead_end:
                    dead_ends.append(dead_end)
                run = []
            dead_end = self._close_run(turn, run)
            if dead_end:
                dead_ends.append(dead_end)
        return dead_ends

    def _close_run(self, turn: Node, run: list[Node]) -> DeadEnd | None:
        if len(run) < self.min_run:
            return None
        hashes = {r.state_hash for r in run if r.state_hash}
        if len(hashes) > 1:
            return None  # state changed between failures: these were different situations, not a dead end
        node_ids: list[str] = []
        for result in run:
            node_ids.extend([result.call_id, result.node_id] if result.call_id else [result.node_id])
        signatures = sorted({r.signature for r in run})
        reasons = [r.reason for r in run if r.reason]
        return DeadEnd(turn.node_id, tuple(node_ids), tuple(signatures), reasons[-1] if reasons else "tool call failed",
                       sum(self.nodes[n].token_cost for n in node_ids if n in self.nodes))

    def collapse(self, dead_end: DeadEnd) -> LessonNode:
        """Prune the branch and add a Lesson-Learned node in its place (deterministic text, auditable ids)."""
        counts: dict[str, int] = {}
        for node_id in dead_end.node_ids:
            node = self.nodes.get(node_id)
            if node is None or node.pruned:
                continue
            node.pruned = True
            node.pruned_by = dead_end.turn_id
            if node.kind == KIND_TOOL_RESULT:
                counts[node.signature] = counts.get(node.signature, 0) + 1
        attempted = tuple(sorted(counts.items()))
        last = self.nodes.get(dead_end.node_ids[-1]) if dead_end.node_ids else None
        order = (last.order + 1) if last is not None else self._next_order()
        digest = hashlib.sha1("|".join(dead_end.node_ids).encode()).hexdigest()[:10]
        text = lesson_text(attempted, dead_end.reason, len(dead_end.node_ids))
        lesson = LessonNode(f"lesson-{digest}", dead_end.turn_id, order, attempted, dead_end.reason,
                            len(dead_end.node_ids), tuple(dead_end.node_ids), dead_end.tokens, text)
        self.lessons.append(lesson)
        return lesson

    def prune_dead_ends(self) -> list[LessonNode]:
        return [self.collapse(d) for d in self.detect_dead_ends()]

    # -- export -------------------------------------------------------------------------------

    def pruned_token_count(self) -> int:
        return sum(n.token_cost for n in self.nodes.values() if n.pruned)

    def dynamic_blocks(self) -> list[Block]:
        """Non-pruned nodes (in order) + lesson nodes, as Zone-B candidate blocks."""
        blocks = [Block(block_id=n.node_id, text=n.text, token_cost=n.token_cost, order=n.order, kind=n.kind) for n in self.nodes.values() if not n.pruned]
        blocks.extend(lesson.to_block() for lesson in self.lessons)
        return sorted(blocks, key=lambda b: (b.order, b.block_id))

    def audit(self) -> dict:
        return {
            "nodes": len(self.nodes), "pruned": sum(1 for n in self.nodes.values() if n.pruned),
            "pruned_tokens": self.pruned_token_count(), "lessons": [lesson.as_dict() for lesson in self.lessons],
        }
