"""Zero-dependency live observability HUD and local control center (loopback-only HTTP server + single-file dark UI)."""

from .server import (
    ALLOWED_ENGINES, ALLOWED_MEMORY_PROVIDERS, APP_ID, ASSET_ALLOWLIST, CONTROL_TARGETS, GLM_RATES_USD_PER_M, DashboardServer,
    HermesCliUnavailable, MemorySearcher, audit_summary, build_kpis, build_snapshot, change_key, control_status, health_payload, hud_log_path, main,
    memory_snapshot, open_readonly, parse_interval, probe_health, read_config_modes, resolve_asset, restart_gateway, run, serve,
    switch_mode, telemetry_snapshot, write_startup_error,
)

__all__ = [
    "ALLOWED_ENGINES", "ALLOWED_MEMORY_PROVIDERS", "APP_ID", "ASSET_ALLOWLIST", "CONTROL_TARGETS", "GLM_RATES_USD_PER_M", "DashboardServer",
    "HermesCliUnavailable", "MemorySearcher", "build_snapshot", "build_kpis", "change_key", "control_status", "health_payload", "hud_log_path",
    "audit_summary", "main", "memory_snapshot", "open_readonly", "parse_interval", "probe_health", "read_config_modes", "resolve_asset", "restart_gateway", "run",
    "serve", "switch_mode", "telemetry_snapshot", "write_startup_error",
]
