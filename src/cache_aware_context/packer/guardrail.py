"""Deterministic loop guardrail — Phase 1's telemetry loop detection wired into the context engine.

``LoopGuardrail.evaluate(tool_calls)`` hashes the ordered tool calls of the finished turn(s) with the
same ``tool_call_hash`` the telemetry store uses and applies two deterministic rules:

- ``consecutive_run``: the same call (name + arguments) repeated ``max_consecutive_same_call`` times in a row;
- ``cycle_repeat``: a block of ``period`` (2..``max_cycle_period``) distinct calls repeated at the tail of the
  sequence more than ``max_cycle_repeats`` times (a-b-a-b-a-b …).

When a rule fires the guardrail produces a fixed **circuit-breaker steering message** that the engine places
in the dynamic suffix only (Zone A is never touched) and logs the intervention to telemetry
(``TelemetryStore.record_guardrail_intervention``). Everything is a pure function of the input sequence.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..telemetry.loopguard import analyze_sequence, tool_call_hash
from ..telemetry.store import TelemetryStore
from .prefix_packer import Block

KIND_CONSECUTIVE = "consecutive_run"
KIND_CYCLE = "cycle_repeat"

CONSECUTIVE_TEMPLATE = (
    "Loop guardrail: the tool call `{name}` was repeated {count} times in a row with identical arguments and the "
    "outcome did not change. Stop repeating it. In one line, summarize what you tried and why it failed, then "
    "take a different approach (another tool, different arguments, or a smaller step). If you cannot proceed, "
    "ask the user one specific question."
)
CYCLE_TEMPLATE = (
    "Loop guardrail: the cycle {names} has already repeated {repeats} times without progress. Stop the cycle. "
    "In one line, summarize what the cycle tried and why it did not work, then take a different approach. "
    "If you cannot proceed, ask the user one specific question."
)


@dataclass(frozen=True, slots=True)
class GuardrailConfig:
    max_consecutive_same_call: int = 3
    max_cycle_repeats: int = 2
    max_cycle_period: int = 4


@dataclass(frozen=True, slots=True)
class GuardrailDecision:
    triggered: bool
    kind: str = ""
    detail: str = ""
    message: str = ""
    steering_block: Block | None = None

    def as_dict(self) -> dict:
        return {"triggered": self.triggered, "kind": self.kind, "detail": self.detail, "message": self.message}


def call_name(call: Mapping[str, object]) -> str:
    function = call.get("function")
    if isinstance(function, Mapping) and function.get("name"):
        return str(function["name"])
    return str(call.get("name") or "unknown")


def detect_cycle_tail(hashes: Sequence[str], *, max_period: int, min_repeats: int) -> tuple[int, int] | None:
    """Smallest period p in 2..max_period whose block repeats >= min_repeats+1 times at the tail, as (p, repeats)."""
    n = len(hashes)
    for period in range(2, max_period + 1):
        need = (min_repeats + 1) * period
        if n < need:
            continue
        block = hashes[n - period:]
        if len(set(block)) < 2:
            continue
        tail = hashes[n - need:]
        if all(tail[i] == block[i % period] for i in range(need)):
            repeats = 1
            while n - (repeats + 2) * period >= 0 and hashes[n - (repeats + 2) * period: n - (repeats + 1) * period] == block:
                repeats += 1
            return period, repeats + 1
    return None


class LoopGuardrail:
    def __init__(self, config: GuardrailConfig | None = None):
        self.config = config or GuardrailConfig()

    def evaluate(self, tool_calls: Sequence[Mapping[str, object]]) -> GuardrailDecision:
        """Evaluate the ordered tool calls (OpenAI ``tool_calls`` rows or ``{name, arguments}`` dicts)."""
        calls = [c for c in (tool_calls or ()) if isinstance(c, Mapping)]
        hashes = [h for h in (tool_call_hash(c) for c in calls) if h]
        if not hashes:
            return GuardrailDecision(False)
        analysis = analyze_sequence(hashes, consecutive_threshold=self.config.max_consecutive_same_call)
        if analysis.max_consecutive_run >= self.config.max_consecutive_same_call:
            run_hash = self._run_hash(hashes, analysis.max_consecutive_run)
            name = next((call_name(c) for c in calls if tool_call_hash(c) == run_hash), "tool")
            message = CONSECUTIVE_TEMPLATE.format(name=name, count=analysis.max_consecutive_run)
            return self._decision(KIND_CONSECUTIVE, f"{name} x{analysis.max_consecutive_run} consecutive identical calls", message, hashes)
        cycle = detect_cycle_tail(hashes, max_period=self.config.max_cycle_period, min_repeats=self.config.max_cycle_repeats)
        if cycle:
            period, repeats = cycle
            block_hashes = hashes[len(hashes) - period:]
            names = "-".join(self._names_for(block_hashes, calls))
            message = CYCLE_TEMPLATE.format(names=names, repeats=repeats)
            return self._decision(KIND_CYCLE, f"cycle of {period} calls repeated {repeats}x", message, hashes)
        return GuardrailDecision(False)

    @staticmethod
    def _run_hash(hashes: Sequence[str], run_len: int) -> str:
        """Hash of the longest consecutive identical run (first one wins ties)."""
        best, best_len = hashes[0], 1
        current, current_len = hashes[0], 1
        for h in hashes[1:]:
            if h == current:
                current_len += 1
            else:
                current, current_len = h, 1
            if current_len > best_len:
                best, best_len = current, current_len
        return best

    @staticmethod
    def _names_for(block_hashes: Sequence[str], calls: Sequence[Mapping[str, object]]) -> list[str]:
        lookup = {}
        for call in calls:
            h = tool_call_hash(call)
            if h and h not in lookup:
                lookup[h] = call_name(call)
        return [lookup.get(h, "tool") for h in block_hashes]

    def _decision(self, kind: str, detail: str, message: str, hashes: Sequence[str]) -> GuardrailDecision:
        digest = hashlib.sha1("|".join(hashes[-12:]).encode()).hexdigest()[:10]
        block = Block(block_id=f"guardrail:{kind}:{digest}", text=message, pinned=True, order=10**9, kind="guardrail")
        return GuardrailDecision(True, kind, detail, message, block)


def record_intervention(store: TelemetryStore | None, session_row: int | None, decision: GuardrailDecision, *,
                        turn_row: int | None = None) -> int | None:
    """Log a guardrail intervention to telemetry; fail-open (returns None on any error)."""
    if store is None or session_row is None or not decision.triggered:
        return None
    try:
        return store.record_guardrail_intervention(session_row, turn_row=turn_row, kind=decision.kind, detail=decision.detail, message=decision.message)
    except Exception:  # telemetry must never break the agent loop
        return None
