"""Hermes plugin integration (Phase 1): the pass-through context engine and the deployer."""

from .deploy import PLUGIN_DIR_NAME, deploy, enable_instructions, plugin_target_dir
from .engine import ENGINE_NAME, CacheAwareTelemetryEngine

__all__ = ["ENGINE_NAME", "PLUGIN_DIR_NAME", "CacheAwareTelemetryEngine", "deploy", "enable_instructions", "plugin_target_dir"]
