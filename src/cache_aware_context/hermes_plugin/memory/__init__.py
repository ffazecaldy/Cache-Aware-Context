"""Hermes Agent memory provider plugin: ``cache-aware-memory``.

Directory-plugin form recognised by ``plugins/memory/__init__.py``: a user provider lives in
``$HERMES_HOME/plugins/cache-aware-memory/`` and is activated by ``memory.provider: cache-aware-memory``
in config.yaml (ONE external memory provider at a time). The loader calls ``register(ctx)`` and expects
``ctx.register_memory_provider(provider)``.

The ``cache_aware_context`` package next to this file is a vendored copy written by
``cache-aware-context deploy``; it needs only the standard library and numpy, both present in the
Hermes runtime.
"""

import logging

logger = logging.getLogger(__name__)


def register(ctx):
    from .cache_aware_context.plugin.memory_provider import CacheAwareMemoryProvider

    logger.info("cache-aware-memory: registering hybrid retrieval memory provider")
    ctx.register_memory_provider(CacheAwareMemoryProvider())
