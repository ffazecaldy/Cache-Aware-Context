"""Cache-Aware Context — a cache-aware Context Engine and Hybrid Memory Provider plugin for Hermes Agent.

Phase 1: a pass-through ``ContextEngine`` (``plugin.engine``) that records prompt-cache,
token, tool-call and latency telemetry to SQLite without altering prompt behaviour.
Phase 2-4: hybrid retrieval, prefix-stable context packing, loop guardrails (see ARCHITECTURE.md).

The package is deliberately dependency-free in Phase 1 (stdlib ``sqlite3`` only) so it can run
inside the Hermes process (``plugins.isolation: in_process``) from Hermes's own venv.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
