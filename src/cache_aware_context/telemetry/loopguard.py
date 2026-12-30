"""Deterministic tool-call hashing and repetition analysis (Phase 1 loop telemetry).

A tool call is identified by ``sha256(name + "\\n" + canonical_json(arguments))[:16]`` where the
canonical JSON sorts keys, so the same call with reordered argument keys hashes identically.
Hermes mints per-occurrence ``_tool_call_uid`` values (never on the wire) — we deliberately hash
the *content* instead, because a repeated call is a repeated call regardless of its runtime id.

Inputs are OpenAI-format message rows as delivered to ``ContextEngine.on_turn_snapshot()``:
frozen read-only mappings (lists become tuples), assistant rows carry ``tool_calls``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

#: Length of one tool-call hash (hex chars of the sha256 prefix).
HASH_PREFIX_LEN = 16
#: Length of a whole-turn sequence hash (hex chars).
SEQUENCE_HASH_LEN = 32
#: Default: a run of >= this many *identical consecutive* calls is a loop warning.
CONSECUTIVE_RUN_THRESHOLD = 3
#: Default: a turn whose repeated-call share is >= this is a loop warning.
REPETITION_RATE_THRESHOLD = 0.5
#: Default: do not judge the repetition rate below this many calls in a turn.
MIN_CALLS_FOR_RATE = 4
#: A turn must issue at least this many calls before its sequence hash counts as a repeated sequence.
MIN_SEQUENCE_LEN = 2

WARNING_CONSECUTIVE_RUN = "consecutive_run"
WARNING_HIGH_REPETITION = "high_repetition"
WARNING_SEQUENCE_REPEAT = "sequence_repeat"


def canonical_json(value: Any) -> str:
    """Stable JSON: sorted keys, no whitespace, non-JSON scalars via ``str``."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _arguments(raw: Any) -> Any:
    """Provider ``arguments`` arrive as a JSON string (OpenAI) or already parsed (Anthropic-style)."""
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        try:
            return json.loads(text)
        except ValueError:
            return raw  # keep the raw string; identical malformed input still hashes identically
    return raw


def tool_call_hash(tool_call: Mapping[str, Any]) -> str | None:
    """16-hex content hash of one tool call, or ``None`` when it carries no function name.

    Accepts both shapes Hermes restores: ``{"function": {"name", "arguments"}}`` and the flat
    ``{"name", "arguments" | "parameters"}`` form.
    """
    fn = tool_call.get("function")
    if isinstance(fn, Mapping):
        name, raw_args = fn.get("name"), fn.get("arguments")
    else:
        name = tool_call.get("name")
        raw_args = tool_call.get("arguments", tool_call.get("parameters"))
    if not isinstance(name, str) or not name:
        return None
    payload = f"{name}\n{canonical_json(_arguments(raw_args))}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:HASH_PREFIX_LEN]


def hashes_from_messages(messages: Iterable[Mapping[str, Any]]) -> list[str]:
    """Ordered tool-call hashes of every assistant row in ``messages`` (transcript order)."""
    out: list[str] = []
    for row in messages:
        if not isinstance(row, Mapping) or row.get("role") != "assistant":
            continue
        calls = row.get("tool_calls")
        if not isinstance(calls, (list, tuple)):
            continue
        for call in calls:
            if isinstance(call, Mapping):
                digest = tool_call_hash(call)
                if digest:
                    out.append(digest)
    return out


def sequence_hash_of(hashes: Sequence[str]) -> str | None:
    """32-hex hash of the whole ordered sequence; ``None`` for an empty sequence."""
    if not hashes:
        return None
    return hashlib.sha256("\n".join(hashes).encode("utf-8")).hexdigest()[:SEQUENCE_HASH_LEN]


def repetition_rate(repeated: int, total: int) -> float:
    """Share of calls whose hash already appeared earlier; ``0.0`` when there are no calls."""
    return repeated / total if total > 0 else 0.0


@dataclass(frozen=True, slots=True)
class SequenceAnalysis:
    """Repetition facts about one turn's tool-call sequence."""

    hashes: tuple[str, ...]
    sequence_hash: str | None
    repeated_calls: int
    max_consecutive_run: int
    warnings: tuple[tuple[str, str], ...]  # (kind, detail_json) in detection order

    @property
    def tool_call_count(self) -> int:
        return len(self.hashes)

    @property
    def repetition_rate(self) -> float:
        return repetition_rate(self.repeated_calls, len(self.hashes))

    @property
    def warning_kinds(self) -> tuple[str, ...]:
        return tuple(kind for kind, _ in self.warnings)


def analyze_sequence(
    hashes: Sequence[str],
    *,
    consecutive_threshold: int = CONSECUTIVE_RUN_THRESHOLD,
    repetition_threshold: float = REPETITION_RATE_THRESHOLD,
    min_calls_for_rate: int = MIN_CALLS_FOR_RATE,
) -> SequenceAnalysis:
    """Pure, deterministic loop analysis of one turn's ordered tool-call hashes.

    Flags (independent, all reported):
    - ``consecutive_run``: the longest run of identical *adjacent* calls reaches ``consecutive_threshold``.
    - ``high_repetition``: with at least ``min_calls_for_rate`` calls, the share of calls whose
      hash already appeared earlier in the turn is >= ``repetition_threshold``.
    """
    seen: set[str] = set()
    repeated = 0
    max_run = 0
    run = 0
    previous: str | None = None
    for digest in hashes:
        if digest in seen:
            repeated += 1
        seen.add(digest)
        run = run + 1 if digest == previous else 1
        previous = digest
        max_run = max(max_run, run)

    warnings: list[tuple[str, str]] = []
    if max_run >= consecutive_threshold:
        warnings.append((WARNING_CONSECUTIVE_RUN, canonical_json({"run": max_run})))
    total = len(hashes)
    if total >= min_calls_for_rate and repetition_rate(repeated, total) >= repetition_threshold:
        warnings.append((WARNING_HIGH_REPETITION, canonical_json({"repeated": repeated, "total": total})))
    return SequenceAnalysis(
        hashes=tuple(hashes),
        sequence_hash=sequence_hash_of(hashes),
        repeated_calls=repeated,
        max_consecutive_run=max_run,
        warnings=tuple(warnings),
    )
