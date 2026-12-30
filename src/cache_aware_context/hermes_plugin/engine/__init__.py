"""Hermes Agent context engine plugin: ``cache-aware-context`` (unified Phase 1 + 2 + 3 engine).

Directory-plugin form recognised by ``plugins/context_engine/__init__.py``: a user engine lives in
``$HERMES_HOME/plugins/cache-aware-context/`` and is activated by ``context.engine: cache-aware-context``
in config.yaml (ONE context engine at a time — this one supersedes ``cache-aware-telemetry`` when enabled).
The loader calls ``register(ctx)`` and expects ``ctx.register_context_engine(engine)``.

The ``cache_aware_context`` package next to this file is a vendored copy written by
``cache-aware-context deploy``; it needs only the standard library and numpy, both present in the
Hermes runtime.
"""

import logging

logger = logging.getLogger(__name__)


def register(ctx):
    from .cache_aware_context.plugin.cache_aware_engine import CacheAwareContextEngine

    logger.info("cache-aware-context: registering prefix-stable packer + DAG pruning + loop guardrail context engine")
    ctx.register_context_engine(CacheAwareContextEngine())
