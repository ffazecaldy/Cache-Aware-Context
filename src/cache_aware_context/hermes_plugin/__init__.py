"""Hermes Agent context engine plugin: ``cache-aware-telemetry``.

Directory-plugin form recognised by ``plugins/context_engine/__init__.py``: a user engine lives in
``$HERMES_HOME/plugins/cache-aware-telemetry/`` and is activated by ``context.engine: cache-aware-telemetry``
in config.yaml (no ``plugins.enabled`` entry needed). The loader calls ``register(ctx)`` and expects
``ctx.register_context_engine(engine)`` (or a ``ContextEngine`` subclass at module level).

The ``cache_aware_context`` package next to this file is a vendored copy written by
``cache-aware-context deploy``; it is stdlib-only so it runs inside the Hermes process as-is.
"""

import logging

logger = logging.getLogger(__name__)


def register(ctx):
    from .cache_aware_context.plugin.engine import CacheAwareTelemetryEngine

    logger.info("cache-aware-telemetry: registering pass-through telemetry context engine")
    ctx.register_context_engine(CacheAwareTelemetryEngine())
