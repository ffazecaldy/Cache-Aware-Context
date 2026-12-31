"""Zero-dependency live observability HUD and local control center (loopback-only HTTP server + single-file dark UI)."""

from .server import (
    ALLOWED_ENGINES, ALLOWED_MEMORY_PROVIDERS, APP_ID, CONTROL_TARGETS, DashboardServer, HermesCliUnavailable, build_kpis, build_snapshot,
    change_key, control_status, health_payload, hud_log_path, main, memory_snapshot, open_readonly, probe_health, read_config_modes,
    restart_gateway, run, serve, switch_mode, telemetry_snapshot, write_startup_error,
)

__all__ = [
    "ALLOWED_ENGINES", "ALLOWED_MEMORY_PROVIDERS", "APP_ID", "CONTROL_TARGETS", "DashboardServer", "HermesCliUnavailable", "build_snapshot",
    "build_kpis", "change_key", "control_status", "health_payload", "hud_log_path", "main", "memory_snapshot", "open_readonly", "probe_health",
    "read_config_modes", "restart_gateway", "run", "serve", "switch_mode", "telemetry_snapshot", "write_startup_error",
]
