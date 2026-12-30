"""Hermes plugin integration: the Phase 1 pass-through context engine, the Phase 3 unified context engine,
the Phase 2 memory provider, and the deployer that installs all of them into a Hermes home."""

from .cache_aware_engine import ENGINE_NAME_FULL, CacheAwareContextEngine
from .deploy import (
    ENGINE_PLUGIN, FULL_PLUGIN, MEMORY_PLUGIN, PLUGIN_DIR_NAME, PLUGINS, DeployError, deploy, deploy_one,
    enable_instructions, plugin_target_dir,
)
from .engine import ENGINE_NAME, CacheAwareTelemetryEngine
from .memory_provider import PROVIDER_NAME, CacheAwareMemoryProvider

__all__ = [
    "ENGINE_NAME", "ENGINE_NAME_FULL", "ENGINE_PLUGIN", "FULL_PLUGIN", "MEMORY_PLUGIN", "PLUGIN_DIR_NAME", "PLUGINS",
    "PROVIDER_NAME", "CacheAwareContextEngine", "CacheAwareMemoryProvider", "CacheAwareTelemetryEngine", "DeployError",
    "deploy", "deploy_one", "enable_instructions", "plugin_target_dir",
]
