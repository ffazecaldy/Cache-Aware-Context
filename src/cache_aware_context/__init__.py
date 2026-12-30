"""Cache-Aware Context — a cache-aware Context Engine and Hybrid Memory Provider plugin for Hermes Agent.

Phase 1: a pass-through ``ContextEngine`` (``plugin.engine``) that records prompt-cache, token, tool-call
and latency telemetry to SQLite without altering prompt behaviour.
Phase 2: a from-scratch hybrid retrieval engine (``retrieval/``: BM25 + int8-quantized vectors + RRF) exposed
as a Hermes ``MemoryProvider`` (``plugin.memory_provider``) and through the ``index`` / ``search`` CLI.
Phase 3-4: prefix-stable context packing, loop guardrails, A/B benchmarks (see ARCHITECTURE.md).

The package is dependency-light on purpose (stdlib + numpy) so it can run inside the Hermes process
(``plugins.isolation: in_process``) from Hermes's own runtime.
"""

__version__ = "0.2.0"

__all__ = ["__version__"]
