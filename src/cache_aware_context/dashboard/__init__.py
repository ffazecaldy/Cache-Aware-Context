"""Zero-dependency live observability HUD (loopback-only HTTP server + single-file dark UI)."""

from .server import DashboardServer, build_snapshot, build_kpis, change_key, main, memory_snapshot, open_readonly, run, serve, telemetry_snapshot

__all__ = [
    "DashboardServer", "build_snapshot", "build_kpis", "change_key", "main", "memory_snapshot", "open_readonly", "run", "serve",
    "telemetry_snapshot",
]
