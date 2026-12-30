"""Telemetry: SQLite store, metric analyzer and deterministic loop detection (Phase 1)."""

from .analyzer import (
    SessionMetrics,
    aggregate,
    cache_hit_ratio,
    percentile,
    repetition_rate,
    uncached_waste,
)
from .store import SCHEMA_VERSION, TelemetryStore

__all__ = [
    "SCHEMA_VERSION",
    "SessionMetrics",
    "TelemetryStore",
    "aggregate",
    "cache_hit_ratio",
    "percentile",
    "repetition_rate",
    "uncached_waste",
]
