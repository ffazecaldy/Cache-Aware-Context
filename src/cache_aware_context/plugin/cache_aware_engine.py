"""Unified ``CacheAwareContextEngine`` (plugin ``cache-aware-context``) — Phase 1 + 2 + 3 in one Hermes engine.

A real ``ContextEngine`` (same contract as ``CacheAwareTelemetryEngine``, which it subclasses: every
compaction verb still delegates to the stock compressor and every API call / turn is still recorded). The
per-request hook ``select_context()`` now *packs* the request:

- **Zone A** = the leading ``system`` messages of the request. Locked on first use (``PrefixLock``, SHA-256
  fingerprint) and returned as the *same objects* every turn, so the provider's prompt cache stays warm.
  It is re-locked only through a controlled reset (host changed the system prompt / session reset).
- **Zone B** = everything else. Mirrored into an incremental ``SessionDAG``; dead-end debug branches (runs of
  failed tool calls that did not advance state) are collapsed into one deterministic lesson text that replaces
  the pruned tool outputs. The loop guardrail (Phase 1 hashes) may insert a steering message right before the
  incoming user message. If the request exceeds the compressor's threshold budget, a 0/1 knapsack decides which
  low-utility dynamic blocks are *stubbed* (content shrunk in place — message count and roles never change, so
  the request stays structurally valid and Zone A is never touched). Optional hybrid retrieval (Phase 2) adds a
  ``<cache-aware-memory>`` block when the budget allows.
- **Fail-safe**: any exception or malformed input -> ``None`` (byte-identical request) and a warning log.
  The engine returns ``None`` whenever nothing needs changing, which is the common case.

Telemetry: ``context_packs`` (one row per changed request) and ``guardrail_interventions``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

from ..packer.dag_pruner import KIND_TOOL_RESULT, LessonNode, SessionDAG
from ..packer.guardrail import GuardrailConfig, GuardrailDecision, LoopGuardrail, record_intervention
from ..packer.prefix_packer import Block, PrefixLock, estimate_tokens, knapsack_select
from ..telemetry.store import TelemetryStore
from .engine import CacheAwareTelemetryEngine

logger = logging.getLogger("cache_aware_context.cache_aware_engine")

ENGINE_NAME_FULL = "cache-aware-context"
DEFAULT_RESERVE_TOKENS = 4_096
DEFAULT_GUARD_WINDOW = 16
DEFAULT_REPACK_TARGET = 0.6     # when over budget, pack the free suffix down to this fraction of the room
STUB_COST = 3
PRUNED_TOOL_STUB = "[pruned: dead-end tool output]"
PRUNED_CONTEXT_STUB = "[pruned: older context]"
KIND_WEIGHT = {"user": 1.0, "assistant": 0.9, "tool": 0.7, "system": 0.8}


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    try:
        return json.dumps(content, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(content)


def _function_of(call: Mapping[str, Any]) -> Mapping[str, Any]:
    function = call.get("function")
    return function if isinstance(function, Mapping) else call


def _message_cost(message: Mapping[str, Any], count: Callable[[str], int] = estimate_tokens) -> int:
    """Token cost of one message under ``count`` (default: the deterministic ~4 chars/token heuristic)."""
    cost = count(_content_text(message.get("content")))
    for call in message.get("tool_calls") or ():
        if isinstance(call, Mapping):
            function = _function_of(call)
            cost += count(str(function.get("name", ""))) + count(str(function.get("arguments", ""))) + 4
    return cost


def _message_key(message: Mapping[str, Any]) -> str:
    """Stable id for a message across requests (same role / text / tool calls -> same id)."""
    digest = hashlib.sha1()
    digest.update(str(message.get("role", "")).encode())
    digest.update(b"\x1f")
    digest.update(_content_text(message.get("content")).encode("utf-8", "surrogatepass"))
    if message.get("tool_call_id"):
        digest.update(b"\x1d")
        digest.update(str(message["tool_call_id"]).encode())  # identical outputs of different calls are different nodes
    for call in message.get("tool_calls") or ():
        if isinstance(call, Mapping):
            digest.update(b"\x1e")
            digest.update(json.dumps(call, sort_keys=True, default=str).encode("utf-8", "surrogatepass"))
    return digest.hexdigest()[:16]


def _prefix_end(request: Sequence[Mapping[str, Any]]) -> int:
    index = 0
    while index < len(request) and isinstance(request[index], Mapping) and request[index].get("role") == "system":
        index += 1
    return index


def _stub(message: Mapping[str, Any], text: str) -> dict[str, Any]:
    return {**message, "content": text}


def _is_stub(message: Mapping[str, Any]) -> bool:
    content = message.get("content")
    return isinstance(content, str) and (content.startswith("[pruned:") or content.startswith("Lesson learned (dead-end branch"))


class CacheAwareContextEngine(CacheAwareTelemetryEngine):
    """Prefix-stable packer + DAG pruning + loop guardrail around the Phase 1 telemetry engine."""

    def __init__(self, db_path: str | None = None, *, store: TelemetryStore | None = None,
                 guardrail_config: GuardrailConfig | None = None, hybrid: Any = None,
                 reserve_tokens: int = DEFAULT_RESERVE_TOKENS, guard_window: int = DEFAULT_GUARD_WINDOW, min_run: int = 2,
                 repack_target: float = DEFAULT_REPACK_TARGET, token_counter: Callable[[str], int] | None = None):
        super().__init__(db_path, store=store)
        # pluggable token cost model: the production engine uses the ~4 chars/token heuristic (zero dependencies, fast);
        # the external audit injects an exact BPE counter (tiktoken cl100k_base) to measure the real drift
        self._count: Callable[[str], int] = token_counter or estimate_tokens
        self._guardrail = LoopGuardrail(guardrail_config)
        self._hybrid = hybrid
        self._reserve_tokens = int(reserve_tokens)
        self._guard_window = int(guard_window)
        self._min_run = int(min_run)
        self._repack_target = min(1.0, max(0.1, float(repack_target)))
        self._prefix = PrefixLock()
        self._dag = SessionDAG(min_run=min_run)
        self._dag_seen: set[str] = set()
        self._call_nodes: list[tuple[str, str, dict[str, Any]]] = []  # (dag node id, OpenAI call id, raw tool_call)
        self._packs = 0
        self._interventions = 0
        self._layout: dict[str, str] = {}  # block_id -> stub text, remembered between repacks (cache stability)
        self._last_prefix_hash: str | None = None  # Zone A fingerprint of the previous select_context call
        self._frame: dict[str, Any] = {}  # observability facts of the current select_context call
        self._last_pack: dict[str, Any] | None = None
        self._last_decision: GuardrailDecision | None = None
        self._last_error: str | None = None

    # -- identity / cloning ------------------------------------------------------------------------

    @property
    def name(self) -> str:
        return ENGINE_NAME_FULL

    def clone_for_agent(self) -> "CacheAwareContextEngine":
        clone = super().clone_for_agent()  # type: ignore[return-value]
        clone._guardrail = LoopGuardrail(self._guardrail.config)
        clone._hybrid = self._hybrid
        clone._reserve_tokens, clone._guard_window, clone._min_run = self._reserve_tokens, self._guard_window, self._min_run
        clone._repack_target = self._repack_target
        return clone

    def _reset_dag(self) -> None:
        self._dag = SessionDAG(min_run=self._min_run)
        self._dag_seen.clear()
        self._call_nodes = []
        self._layout = {}  # history was rewritten: positions (block ids) are no longer stable

    # -- Zone A ------------------------------------------------------------------------------------

    def _zone_a(self, request: Sequence[Mapping[str, Any]]) -> list[Block]:
        end = _prefix_end(request)
        return [Block(block_id=f"zone-a:{i}:{_message_key(request[i])}", text=_content_text(request[i].get("content")),
                      token_cost=self._count(_content_text(request[i].get("content"))), pinned=True, order=i, kind="system")
                for i in range(end)]

    def _message_cost(self, message: Mapping[str, Any]) -> int:
        return _message_cost(message, self._count)

    def _sync_prefix(self, request: Sequence[Mapping[str, Any]]) -> str:
        """Lock Zone A on first use; controlled reset when the host changed the system head. Returns the fingerprint."""
        zone_a = self._zone_a(request)
        if not zone_a:
            return ""
        if self._prefix.locked and not self._prefix.matches(zone_a):
            logger.info("cache-aware-context: system prefix changed by the host; controlled reset (generation %d)", self._prefix.generation)
            self._prefix.reset(zone_a)
        elif not self._prefix.locked:
            self._prefix.lock(zone_a)
        return self._prefix.fingerprint or ""

    # -- Zone B: DAG -------------------------------------------------------------------------------

    def _feed_dag(self, dynamic: Sequence[tuple[int, Mapping[str, Any]]]) -> None:
        """Add unseen messages to the DAG and prune newly detected dead-ends."""
        for _, message in dynamic:
            key = _message_key(message)
            if key in self._dag_seen or _is_stub(message):  # our own stubs never re-enter the DAG
                continue
            self._dag_seen.add(key)
            role = message.get("role")
            if role == "user":
                self._dag.add_turn(_content_text(message.get("content")))
            elif role == "assistant":
                for call in message.get("tool_calls") or ():
                    if isinstance(call, Mapping):
                        function = _function_of(call)
                        openai_id = str(call.get("id") or "")
                        node = self._dag.add_tool_call(str(function.get("name", "")), function.get("arguments"), call_id=openai_id)
                        self._call_nodes.append((node.node_id, openai_id, dict(call)))
            elif role == "tool":
                openai_id = str(message.get("tool_call_id") or "")
                node = next((self._dag.nodes[n] for n, oid, _ in self._call_nodes if oid == openai_id), None)
                if node is not None:
                    self._dag.add_tool_result(node, message.get("content"))
        self._dag.prune_dead_ends()

    def _pruned_plan(self) -> tuple[set[str], dict[str, str]]:
        """(OpenAI call ids whose results are pruned, lesson text per OpenAI call id)."""
        dag_to_openai = {node_id: openai_id for node_id, openai_id, _ in self._call_nodes}
        pruned: set[str] = set()
        text_for: dict[str, str] = {}
        for node in self._dag.nodes.values():
            if node.kind == KIND_TOOL_RESULT and node.pruned and node.call_id in dag_to_openai:
                pruned.add(dag_to_openai[node.call_id])
        for lesson in self._dag.lessons:
            openai_ids = [dag_to_openai[n] for n in lesson.original_ids if n in dag_to_openai]
            for openai_id in openai_ids:
                text_for[openai_id] = PRUNED_TOOL_STUB
            if openai_ids:
                text_for[openai_ids[-1]] = lesson.text  # the branch's last result carries the full lesson
        return pruned, text_for

    # -- guardrail ---------------------------------------------------------------------------------

    def _evaluate_guardrail(self) -> GuardrailDecision:
        calls = [raw for _, _, raw in self._call_nodes[-self._guard_window:]]
        return self._guardrail.evaluate(calls) if calls else GuardrailDecision(False)

    # -- packing -----------------------------------------------------------------------------------

    def select_context(self, request_messages, *, conversation_messages=None, incoming_message=None, budget_tokens: int = 0, **kwargs):
        """Pack the request (Zone A unchanged, Zone B pruned/packed) or return ``None`` (byte-identical).

        Every call — including untouched and fallback ones — writes one ``pack_events`` telemetry row
        (fail-safe: observability never breaks the turn).
        """
        super().select_context(request_messages, conversation_messages=conversation_messages,
                               incoming_message=incoming_message, budget_tokens=budget_tokens)
        started = time.perf_counter()
        self._frame = {"prefix_hash": self._prefix.fingerprint or "", "prefix_stable": True, "repacked": False,
                       "prefix_tokens": 0, "suffix_tokens": 0, "budget_tokens": 0, "selected_blocks": 0, "dropped_blocks": 0,
                       "dead_ends_pruned": 0, "tokens_pruned": 0, "guardrail_triggered": False, "fallback_passthrough": False}
        try:
            result = self._pack(request_messages, budget_tokens, started)
        except Exception as exc:
            self._last_error = repr(exc)
            self._frame["fallback_passthrough"] = True
            logger.warning("cache-aware-context: select_context failed; using the unmodified request (%s)", exc)
            result = None
        self._log_pack_event(started)
        return result

    def _log_pack_event(self, started: float) -> None:
        frame = dict(self._frame)
        pack_ms = (time.perf_counter() - started) * 1000.0
        try:
            self.store.record_pack_event(
                self.__dict__.get("_session_id") or "(unknown)", prefix_hash=frame["prefix_hash"], prefix_stable=frame["prefix_stable"],
                repacked=frame["repacked"], prefix_tokens=frame["prefix_tokens"], suffix_tokens=frame["suffix_tokens"],
                budget_tokens=frame["budget_tokens"], selected_blocks=frame["selected_blocks"], dropped_blocks=frame["dropped_blocks"],
                dead_ends_pruned=frame["dead_ends_pruned"], tokens_pruned=frame["tokens_pruned"],
                guardrail_triggered=frame["guardrail_triggered"], pack_ms=pack_ms, fallback_passthrough=frame["fallback_passthrough"],
            )
        except Exception as exc:
            logger.debug("cache-aware-context: pack event telemetry failed: %s", exc)

    def _budget(self, budget_tokens: int) -> int:
        """Dynamic-zone budget = compressor threshold of the model window minus a completion reserve; 0 = unknown."""
        window = int(budget_tokens or 0) or int(self.context_length or 0)
        if window <= 0:
            return 0
        return max(0, int(window * float(self.threshold_percent or 0.75)) - self._reserve_tokens)

    def _retrieved_blocks(self, last_message: Mapping[str, Any]) -> list[Block]:
        if self._hybrid is None or last_message.get("role") != "user":
            return []
        query = _content_text(last_message.get("content"))
        if not query.strip():
            return []
        try:
            blocks = []
            for hit in self._hybrid.search(query, 3):
                chunk = getattr(hit, "chunk", None)
                text = getattr(chunk, "text", "") or ""
                if text:
                    blocks.append(Block(block_id=f"retrieved:{getattr(chunk, 'path', '?')}:{getattr(chunk, 'start_line', 0)}", text=text,
                                        token_cost=self._count(text), utility=0.3 + min(float(getattr(hit, "score", 1.0) or 1.0), 1.0), order=-1, kind="retrieved"))
            return blocks
        except Exception as exc:  # retrieval is optional and must never break the request
            logger.debug("cache-aware-context: hybrid retrieval skipped: %s", exc)
            return []

    def _pack(self, request_messages, budget_tokens: int, started: float):
        if not isinstance(request_messages, list) or not request_messages or not all(isinstance(m, Mapping) for m in request_messages):
            self._frame["fallback_passthrough"] = True  # nothing to pack: request passes through untouched
            return None
        with self._lock:
            fingerprint = self._sync_prefix(request_messages)
            self._frame.update(prefix_hash=fingerprint, prefix_stable=(self._last_prefix_hash in (None, fingerprint)))
            self._last_prefix_hash = fingerprint
            prefix_len = len(self._prefix.blocks)
            dynamic = list(enumerate(request_messages))[prefix_len:]
            if not dynamic:
                self._frame.update(prefix_tokens=sum(self._message_cost(request_messages[i]) for i in range(prefix_len)))
                return None
            lessons_before = len(self._dag.lessons)
            self._feed_dag(dynamic)
            new_lessons = self._dag.lessons[lessons_before:]
            self._frame.update(dead_ends_pruned=len(new_lessons), tokens_pruned=sum(l.tokens_saved for l in new_lessons))
            pruned_call_ids, lesson_text_for = self._pruned_plan()
            decision = self._evaluate_guardrail()
            self._last_decision = decision
            self._frame["guardrail_triggered"] = decision.triggered
            budget = self._budget(budget_tokens)
            self._frame["budget_tokens"] = budget

            # --- Zone B candidate blocks (same objects; stubbing happens in place) ---------------------
            n = len(dynamic)
            blocks: list[Block] = []
            for position, (original_index, message) in enumerate(dynamic):
                role = str(message.get("role", ""))
                content = message.get("content")
                multimodal = content is not None and not isinstance(content, str)
                pinned = position == n - 1 or multimodal or bool(message.get("tool_calls"))
                utility = KIND_WEIGHT.get(role, 0.5) * (position + 1) / n
                if str(message.get("tool_call_id") or "") in pruned_call_ids:
                    utility = 0.0
                blocks.append(Block(block_id=f"{original_index}:{_message_key(message)}", token_cost=self._message_cost(message),
                                    utility=utility, pinned=pinned, order=position, kind=role))

            retrieved = self._retrieved_blocks(dynamic[-1][1])
            prefix_tokens = sum(self._message_cost(request_messages[i]) for i in range(prefix_len))
            dynamic_tokens = sum(b.token_cost for b in blocks)
            retrieved_tokens = sum(b.token_cost for b in retrieved)
            self._frame["prefix_tokens"] = prefix_tokens
            self._frame["selected_blocks"] = len(blocks) + len(retrieved)

            selection = None
            dropped_ids: set[str] = set()
            picked_retrieved: list[Block] = list(retrieved)
            layout_changed = False
            stub_floor = STUB_COST * n
            assembled = prefix_tokens + retrieved_tokens + sum(STUB_COST if b.block_id in self._layout else b.token_cost for b in blocks)
            if budget and assembled > budget:
                # Repack with hysteresis. The host hands us the FULL history every turn (our output is never
                # persisted), so the layout must be remembered: already-stubbed blocks stay stubs (cost 0 in the
                # DP, their stub cost is in the floor) and the free blocks are packed down to ``repack_target``
                # of the room. Following turns then append to this layout untouched -> pure-append requests
                # (cache hits) until the assembled request exceeds the budget again.
                room = budget - prefix_tokens - stub_floor - retrieved_tokens
                dp_blocks = [replace(b, token_cost=0, pinned=True) if b.block_id in self._layout else b for b in blocks]
                selection = knapsack_select(dp_blocks, max(0, int(room * self._repack_target)))
                dropped_ids = set(selection.dropped_ids) | set(self._layout)
                new_layout = {b.block_id: (PRUNED_TOOL_STUB if b.kind == "tool" else PRUNED_CONTEXT_STUB) for b in blocks if b.block_id in dropped_ids}
                layout_changed = new_layout != self._layout
                self._layout = new_layout
                dropped_ids = set(self._layout)
                self._frame.update(repacked=layout_changed, dropped_blocks=len(self._layout))
                spare = budget - prefix_tokens - sum(STUB_COST if b.block_id in dropped_ids else b.token_cost for b in blocks) - retrieved_tokens
                picked_retrieved = []
                for block in retrieved:
                    if block.token_cost <= spare:
                        picked_retrieved.append(block)
                        spare -= block.token_cost

            # --- rebuild -------------------------------------------------------------------------------
            output: list[dict[str, Any]] = [request_messages[i] for i in range(prefix_len)]
            changed = False

            def place(message: dict[str, Any]) -> None:
                """Insert right before the trailing user message. Requests that do not end with a user turn
                get nothing injected now (a system row between tool results may be rejected by some
                providers); the decision is still logged and the next turn re-evaluates it."""
                nonlocal changed
                if output and output[-1].get("role") == "user" and output[-2] != message:
                    output.insert(len(output) - 1, message)
                    changed = True
            for block in blocks:
                original_index = int(block.block_id.split(":", 1)[0])
                message = request_messages[original_index]
                call_id = str(message.get("tool_call_id") or "")
                if call_id and call_id in pruned_call_ids:
                    new = _stub(message, lesson_text_for.get(call_id, PRUNED_TOOL_STUB))
                elif block.block_id in self._layout:
                    new = _stub(message, self._layout[block.block_id])
                else:
                    new = message
                if new != message:
                    changed = True
                output.append(new)
            if picked_retrieved:
                place({"role": "system", "content": "<cache-aware-memory>\n" + "\n".join(b.text for b in picked_retrieved) + "\n</cache-aware-memory>"})
            if decision.triggered:
                place({"role": "system", "content": decision.message})
            if not changed:
                self._frame["suffix_tokens"] = dynamic_tokens + retrieved_tokens
                return None
            latency_ms = (time.perf_counter() - started) * 1000.0
            self._frame.update(suffix_tokens=sum(self._message_cost(m) for m in output[prefix_len:]), selected_blocks=len(output) - prefix_len)
            if layout_changed or pruned_call_ids or picked_retrieved or decision.triggered or self._packs == 0:
                self._record(fingerprint, prefix_tokens, sum(self._message_cost(m) for m in output[prefix_len:]), budget,
                             len(output) - prefix_len, len(self._layout),
                             self._method(bool(pruned_call_ids), selection if layout_changed else None, picked_retrieved),
                             decision, latency_ms)
            return output

    @staticmethod
    def _method(has_pruned: bool, selection, picked_retrieved) -> str:
        parts = []
        if has_pruned:
            parts.append("dag")
        if selection is not None and selection.dropped:
            parts.append(f"knapsack-{selection.method}")
        if picked_retrieved:
            parts.append("retrieval")
        return "+".join(parts) or "none"

    def _record(self, fingerprint: str, prefix_tokens: int, dynamic_tokens: int, budget: int, selected: int, dropped: int,
                method: str, decision: GuardrailDecision, latency_ms: float) -> None:
        try:
            row = self._ensure_session_row()
            self.store.record_context_pack(row, fingerprint=fingerprint, prefix_tokens=prefix_tokens, dynamic_tokens=dynamic_tokens,
                                           budget_tokens=budget, selected_count=selected, dropped_count=dropped, method=method,
                                           guardrail_kind=decision.kind if decision.triggered else None, latency_ms=latency_ms)
            self._packs += 1
            if decision.triggered and record_intervention(self.store, row, decision) is not None:
                self._interventions += 1
        except Exception as exc:
            logger.debug("cache-aware-context: pack telemetry failed: %s", exc)
        self._last_pack = {"fingerprint": fingerprint[:16], "prefix_tokens": prefix_tokens, "dynamic_tokens": dynamic_tokens,
                           "budget": budget, "dropped": dropped, "method": method, "guardrail": decision.kind or None}

    # -- lifecycle ---------------------------------------------------------------------------------

    def on_compaction_ended(self, event: Any) -> None:
        super().on_compaction_ended(event)
        if getattr(event, "committed", False):
            with self._lock:  # history was rewritten: stale node ids out; Zone A stays locked
                self._reset_dag()

    def on_session_reset(self) -> None:
        super().on_session_reset()
        with self._lock:
            self._prefix.reset()
            self._last_prefix_hash = None
            self._reset_dag()

    def get_status(self) -> dict[str, Any]:
        status = super().get_status()
        status["engine"] = ENGINE_NAME_FULL
        status["packer"] = {
            "prefix_locked": self._prefix.locked, "prefix_generation": self._prefix.generation, "prefix_resets": self._prefix.resets,
            "prefix_fingerprint": (self._prefix.fingerprint or "")[:16], "packs": self._packs, "interventions": self._interventions,
            "last_pack": self._last_pack, "last_guardrail": self._last_decision.kind if self._last_decision else None,
            "last_error": self._last_error, **self._dag.audit(),
        }
        return status
