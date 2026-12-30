"""Metric computation over recorded telemetry rows (pure functions, no I/O).

Definitions (documented once, used everywhere):
- ``cache_hit_ratio``      = cache_read_tokens / prompt_tokens  (weight by sums, never mean of ratios)
- ``uncached_input_tokens``= sum of ``input_tokens``: the canonical bucket Hermes computes as
                             prompt minus cache reads/writes (agent/turn_usage.py), i.e. tokens the
                             provider actually re-processed
- ``uncached_waste_tokens``= uncached_input_tokens beyond the session's FIRST prompt (that one is
                             inherently uncached) — a heuristic "should have been cached" baseline
- ``tool_repetition_rate`` = repeated_calls / tool_calls over all turns of a session
- ``p50/p95 latency``      = linear-interpolated percentiles of per-API-call latency (ms)
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


def cache_hit_ratio(cached_tokens: int, prompt_tokens: int) -> float:
    """``cached / prompt``; ``0.0`` when the prompt is empty."""
    return cached_tokens / prompt_tokens if prompt_tokens > 0 else 0.0


def repetition_rate(repeated: int, total: int) -> float:
    """``repeated / total``; ``0.0`` when there is nothing to divide."""
    return repeated / total if total > 0 else 0.0


def percentile(values: Iterable[float | None], p: float) -> float | None:
    """Linear-interpolated percentile (numpy ``method='linear'``); ``None`` for no values."""
    if not 0.0 <= p <= 100.0:
        raise ValueError(f"percentile p must be in [0, 100], got {p}")
    xs = sorted(float(v) for v in values if v is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * (p / 100.0)
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def uncached_waste(uncached_input_tokens: int, first_call_prompt_tokens: int | None) -> int:
    """Uncached input tokens beyond the first call's prompt (which can never be a cache read)."""
    return max(0, int(uncached_input_tokens) - int(first_call_prompt_tokens or 0))


def _int(value: Any) -> int:
    return 0 if value is None else int(value)


def _opt_float(value: Any) -> float | None:
    return None if value is None else float(value)


@dataclass(frozen=True, slots=True)
class SessionMetrics:
    """Aggregated telemetry for one recorded session (or for the whole DB when used as a summary)."""

    session_row: int | None
    session_id: str
    hermes_home: str
    model: str | None
    platform: str | None
    context_length: int | None
    started_at: float | None
    ended_at: float | None
    turns: int
    api_calls: int
    usage_available_calls: int
    prompt_tokens: int
    cached_tokens: int
    input_tokens: int
    completion_tokens: int
    cache_write_tokens: int
    reasoning_tokens: int
    total_tokens: int
    cache_hit_ratio: float
    first_call_prompt_tokens: int
    uncached_waste_tokens: int
    tool_calls: int
    repeated_calls: int
    tool_repetition_rate: float
    warning_turns: int
    sequence_repeated_turns: int
    compactions: int
    p50_latency_ms: float | None
    p95_latency_ms: float | None


def session_metrics(
    session: Mapping[str, Any],
    api_calls: Sequence[Mapping[str, Any]],
    turns: Sequence[Mapping[str, Any]],
    *,
    compactions: int = 0,
) -> SessionMetrics:
    """Build a :class:`SessionMetrics` from one ``sessions`` row and its ``api_calls``/``turns`` rows.

    Rows may be ``sqlite3.Row`` or dicts; only ``row["column"]`` access is used.
    """
    calls = sorted(api_calls, key=lambda r: _int(r["seq"]))
    first_prompt = next((_int(r["prompt_tokens"]) for r in calls if r["usage_available"]), 0)
    prompt = sum(_int(r["prompt_tokens"]) for r in calls)
    uncached = sum(_int(r["input_tokens"]) for r in calls)
    latencies = [_opt_float(r["latency_ms"]) for r in calls]
    tool_calls = sum(_int(t["tool_call_count"]) for t in turns)
    repeated = sum(_int(t["repeated_calls"]) for t in turns)
    return SessionMetrics(
        session_row=_int(session["id"]) if session is not None else None,
        session_id=str(session["session_id"]) if session is not None else "*",
        hermes_home=str(session["hermes_home"]) if session is not None else "*",
        model=session["model"] if session is not None else None,
        platform=session["platform"] if session is not None else None,
        context_length=_int(session["context_length"]) if session is not None and session["context_length"] is not None else None,
        started_at=_opt_float(session["started_at"]) if session is not None else None,
        ended_at=_opt_float(session["ended_at"]) if session is not None else None,
        turns=len(turns),
        api_calls=len(calls),
        usage_available_calls=sum(1 for r in calls if r["usage_available"]),
        prompt_tokens=prompt,
        cached_tokens=sum(_int(r["cached_tokens"]) for r in calls),
        input_tokens=uncached,
        completion_tokens=sum(_int(r["completion_tokens"]) for r in calls),
        cache_write_tokens=sum(_int(r["cache_write_tokens"]) for r in calls),
        reasoning_tokens=sum(_int(r["reasoning_tokens"]) for r in calls),
        total_tokens=sum(_int(r["total_tokens"]) for r in calls),
        cache_hit_ratio=cache_hit_ratio(sum(_int(r["cached_tokens"]) for r in calls), prompt),
        first_call_prompt_tokens=first_prompt,
        uncached_waste_tokens=uncached_waste(uncached, first_prompt),
        tool_calls=tool_calls,
        repeated_calls=repeated,
        tool_repetition_rate=repetition_rate(repeated, tool_calls),
        warning_turns=sum(1 for t in turns if t["loop_warning"]),
        sequence_repeated_turns=sum(_int(t["sequence_repeated"]) for t in turns),
        compactions=compactions,
        p50_latency_ms=percentile(latencies, 50),
        p95_latency_ms=percentile(latencies, 95),
    )


def aggregate(metrics: Sequence[SessionMetrics], *, latencies: Iterable[float | None] | None = None) -> SessionMetrics:
    """Sum several session metrics into one summary row.

    Ratios are recomputed from the summed numerators/denominators (never averaged). Latency
    percentiles are exact only when ``latencies`` (every raw per-call latency) is supplied; otherwise
    they are ``None`` rather than a misleading average of percentiles.
    """
    rows = list(metrics)
    sums = {f: sum(getattr(m, f) for m in rows) for f in (
        "turns", "api_calls", "usage_available_calls", "prompt_tokens", "cached_tokens", "input_tokens",
        "completion_tokens", "cache_write_tokens", "reasoning_tokens", "total_tokens", "tool_calls",
        "repeated_calls", "warning_turns", "sequence_repeated_turns", "compactions",
    )}
    if latencies is None:
        p50 = p95 = None
    else:
        p50, p95 = percentile(latencies, 50), percentile(latencies, 95)
    return SessionMetrics(
        session_row=None,
        session_id=f"{len(rows)} session(s)",
        hermes_home="*",
        model=None,
        platform=None,
        context_length=None,
        started_at=min((m.started_at for m in rows if m.started_at is not None), default=None),
        ended_at=max((m.ended_at for m in rows if m.ended_at is not None), default=None),
        cache_hit_ratio=cache_hit_ratio(sums["cached_tokens"], sums["prompt_tokens"]),
        first_call_prompt_tokens=sum(m.first_call_prompt_tokens for m in rows),
        uncached_waste_tokens=sum(m.uncached_waste_tokens for m in rows),
        tool_repetition_rate=repetition_rate(sums["repeated_calls"], sums["tool_calls"]),
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        **sums,
    )
