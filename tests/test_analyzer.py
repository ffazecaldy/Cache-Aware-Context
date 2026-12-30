"""Analyzer: cache hit ratio, percentiles, uncached waste, repetition rate, session/aggregate metrics."""

from __future__ import annotations

import pytest

from cache_aware_context.telemetry.analyzer import (
    aggregate, cache_hit_ratio, percentile, repetition_rate, session_metrics, uncached_waste,
)
from conftest import hermes_usage
from cache_aware_context.telemetry.store import usage_tokens


def _call(seq: int, *, latency=None, usage=None, available=1) -> dict:
    tokens = usage_tokens(usage)
    return {"seq": seq, "latency_ms": latency, "usage_available": available, **tokens}


def _turn(seq: int, *, tool_calls=0, repeated=0, warning=None, sequence_repeated=0) -> dict:
    return {"seq": seq, "tool_call_count": tool_calls, "repeated_calls": repeated, "loop_warning": warning,
            "sequence_repeated": sequence_repeated}


def _session(sid: str, row_id: int = 1) -> dict:
    return {"id": row_id, "session_id": sid, "hermes_home": "h", "model": "glm-5.4", "platform": "cli",
            "context_length": 200000, "started_at": 1.0, "ended_at": None}


def test_cache_hit_ratio():
    assert cache_hit_ratio(800, 1000) == pytest.approx(0.8)
    assert cache_hit_ratio(0, 0) == 0.0
    assert cache_hit_ratio(10, 0) == 0.0


def test_repetition_rate():
    assert repetition_rate(2, 8) == pytest.approx(0.25)
    assert repetition_rate(0, 0) == 0.0


def test_percentile_linear_interpolation_matches_numpy_default():
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile([10, 30, 20, 40], 25) == pytest.approx(17.5)
    assert percentile([120, 300], 95) == pytest.approx(291.0)
    assert percentile([5], 95) == 5.0
    assert percentile([0], 0) == 0.0


def test_percentile_empty_and_invalid():
    assert percentile([], 50) is None
    assert percentile([None, None], 50) is None
    with pytest.raises(ValueError):
        percentile([1], 101)


def test_uncached_waste():
    assert uncached_waste(500, 1000) == 0  # fully-cached session after a bigger first prompt
    assert uncached_waste(1500, 1000) == 500
    assert uncached_waste(300, None) == 300


def test_session_metrics_from_rows():
    session = _session("s1")
    calls = [
        _call(2, latency=300.0, usage=hermes_usage(prompt=1000, cached=1000, input_=0)),
        _call(1, latency=100.0, usage=hermes_usage(prompt=1000, cached=0, input_=1000)),
        _call(3, latency=None, usage={}, available=0),
    ]
    turns = [_turn(1, tool_calls=4, repeated=2, warning="consecutive_run"), _turn(2, tool_calls=2, repeated=0, sequence_repeated=1)]
    m = session_metrics(session, calls, turns, compactions=1)
    assert m.session_row == 1 and m.session_id == "s1" and m.model == "glm-5.4"
    assert m.api_calls == 3 and m.usage_available_calls == 2 and m.turns == 2
    assert m.prompt_tokens == 2000 and m.cached_tokens == 1000 and m.cache_hit_ratio == pytest.approx(0.5)
    assert m.input_tokens == 1000 and m.first_call_prompt_tokens == 1000 and m.uncached_waste_tokens == 0
    assert m.completion_tokens == 100 and m.total_tokens == 2100
    assert m.p50_latency_ms == pytest.approx(200.0) and m.p95_latency_ms == pytest.approx(290.0)
    assert m.tool_calls == 6 and m.repeated_calls == 2 and m.tool_repetition_rate == pytest.approx(1 / 3)
    assert m.warning_turns == 1 and m.sequence_repeated_turns == 1 and m.compactions == 1
    assert m.started_at == 1.0 and m.ended_at is None and m.context_length == 200000


def test_session_metrics_empty_session():
    m = session_metrics(_session("s"), [], [])
    assert m.api_calls == 0 and m.cache_hit_ratio == 0.0 and m.p50_latency_ms is None
    assert m.first_call_prompt_tokens == 0 and m.uncached_waste_tokens == 0


def test_aggregate_weights_ratios_and_needs_raw_latencies():
    a = session_metrics(_session("a", 1), [_call(1, latency=10.0, usage=hermes_usage(prompt=1000, cached=1000, input_=0))], [])
    b = session_metrics(_session("b", 2), [_call(1, latency=50.0, usage=hermes_usage(prompt=1000, cached=0, input_=1000))], [_turn(1, tool_calls=2, repeated=2, warning="high_repetition")])
    total = aggregate([a, b])
    assert total.session_row is None and total.session_id == "2 session(s)"
    assert total.api_calls == 2 and total.cache_hit_ratio == pytest.approx(0.5)  # sum-based, not mean of 1.0/0.0
    assert total.uncached_waste_tokens == 0 and total.tool_repetition_rate == pytest.approx(1.0)
    assert total.warning_turns == 1 and total.started_at == 1.0
    assert total.p50_latency_ms is None and total.p95_latency_ms is None  # no raw latencies -> not approximated
    exact = aggregate([a, b], latencies=[10.0, 50.0])
    assert exact.p50_latency_ms == pytest.approx(30.0) and exact.p95_latency_ms == pytest.approx(48.0)


def test_aggregate_empty():
    total = aggregate([])
    assert total.api_calls == 0 and total.session_id == "0 session(s)" and total.started_at is None
