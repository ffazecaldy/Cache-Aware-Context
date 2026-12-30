"""Hermes plugin integration: the Phase 1 pass-through context engine, the Phase 2 memory provider,
and the deployer that installs both into a Hermes home."""

from .deploy import (
    ENGINE_PLUGIN, MEMORY_PLUGIN, PLUGIN_DIR_NAME, PLUGINS, DeployError, deploy, deploy_one,
    enable_instructions, plugin_target_dir,
)
from .engine import ENGINE_NAME, CacheAwareTelemetryEngine
from .memory_provider import PROVIDER_NAME, CacheAwareMemoryProvider

__all__ = [
    "ENGINE_NAME", "ENGINE_PLUGIN", "MEMORY_PLUGIN", "PLUGIN_DIR_NAME", "PLUGINS", "PROVIDER_NAME",
    "CacheAwareMemoryProvider", "CacheAwareTelemetryEngine", "DeployError", "deploy", "deploy_one",
    "enable_instructions", "plugin_target_dir",
]
