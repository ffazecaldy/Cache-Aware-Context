"""Install the Hermes plugins into a Hermes home.

Hermes discovers user plugins in ``$HERMES_HOME/plugins/<name>/`` and activates them by config key,
not by import: ``context.engine: cache-aware-telemetry`` (the Phase 1 context engine) and
``memory.provider: cache-aware-memory`` (the Phase 2 memory provider). Under the default
``plugins.isolation: in_process`` a plugin is imported *inside* the Hermes process from Hermes's own
runtime, so each plugin directory must be self-contained: ``deploy`` vendors a copy of
``cache_aware_context`` next to a thin ``__init__.py`` whose ``register(ctx)`` calls the loader's
registration method (``register_context_engine`` / ``register_memory_provider``).

Re-run ``deploy`` after changing the package (the copies are refreshed in place). Nothing is written to
``config.yaml``: activation is a separate, explicit step.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from .engine import ENGINE_NAME
from .cache_aware_engine import ENGINE_NAME_FULL
from .memory_provider import PROVIDER_NAME


class DeployError(RuntimeError):
    """Refused to overwrite a plugin directory that is not ours."""


@dataclass(frozen=True)
class PluginSpec:
    name: str                 # directory name and config value
    config_key: str           # "context.engine" / "memory.provider"
    template_dir: str         # package subdirectory holding __init__.py + plugin.yaml
    marker: str               # must appear in the deployed __init__.py (loader heuristic)


ENGINE_PLUGIN = PluginSpec(ENGINE_NAME, "context.engine", "hermes_plugin", "register_context_engine")
FULL_PLUGIN = PluginSpec(ENGINE_NAME_FULL, "context.engine", "hermes_plugin/engine", "register_context_engine")
MEMORY_PLUGIN = PluginSpec(PROVIDER_NAME, "memory.provider", "hermes_plugin/memory", "register_memory_provider")
PLUGINS: tuple[PluginSpec, ...] = (ENGINE_PLUGIN, FULL_PLUGIN, MEMORY_PLUGIN)

#: Backwards-compatible aliases for the Phase 1 engine plugin.
PLUGIN_DIR_NAME = ENGINE_NAME
PLUGIN_NAME = ENGINE_DIR_NAME = ENGINE_NAME
MARKER = ENGINE_PLUGIN.marker


def package_source_dir() -> Path:
    """The ``cache_aware_context`` package directory (the deployer's own package)."""
    return Path(__file__).resolve().parent.parent


def resolve_hermes_home(hermes_home: str | Path | None = None) -> Path:
    """Explicit path, else ``$HERMES_HOME``, else ``~/.hermes``."""
    if hermes_home:
        return Path(hermes_home).expanduser()
    env = os.environ.get("HERMES_HOME")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".hermes"


def plugin_target_dir(hermes_home: str | Path | None = None, spec: PluginSpec = ENGINE_PLUGIN) -> Path:
    return resolve_hermes_home(hermes_home) / "plugins" / spec.name


def _is_ours(init_file: Path, marker: str) -> bool:
    try:
        return marker in init_file.read_text(encoding="utf-8-sig")
    except OSError:
        return False


def deploy_one(spec: PluginSpec, hermes_home: str | Path | None = None, *, force: bool = False) -> Path:
    """Copy one plugin into ``$HERMES_HOME/plugins/<name>/`` and return that path."""
    src_pkg = package_source_dir()
    target = plugin_target_dir(hermes_home, spec)
    init_file = target / "__init__.py"
    if init_file.exists() and not _is_ours(init_file, spec.marker) and not force:
        raise DeployError(f"{target} exists and is not a {spec.name} plugin; pass force=True to replace it")
    template_dir = src_pkg / spec.template_dir
    target.mkdir(parents=True, exist_ok=True)
    pkg_copy = target / "cache_aware_context"
    if pkg_copy.exists():
        shutil.rmtree(pkg_copy)
    shutil.copytree(src_pkg, pkg_copy, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "hermes_plugin"))
    shutil.copyfile(template_dir / "__init__.py", init_file)
    shutil.copyfile(template_dir / "plugin.yaml", target / "plugin.yaml")
    return target


def deploy(hermes_home: str | Path | None = None, *, force: bool = False, specs: tuple[PluginSpec, ...] = PLUGINS) -> list[Path]:
    """Install every plugin in ``specs`` (default: engine + memory). Returns the deployed directories."""
    return [deploy_one(spec, hermes_home, force=force) for spec in specs]


def enable_instructions(hermes_home: str | Path | None = None, *, specs: tuple[PluginSpec, ...] = PLUGINS) -> str:
    """Exact commands that activate the deployed plugins (config only; take effect after a gateway/app restart)."""
    home = resolve_hermes_home(hermes_home)
    config = home / "config.yaml"
    engines = [s for s in specs if s.config_key == "context.engine"]
    others = [s for s in specs if s.config_key != "context.engine"]
    lines = [f"1) Activate — edit {config} (or use `hermes config set`):"]
    if engines:
        lines.append("     context.engine — choose ONE (the full engine supersedes the telemetry engine when enabled):")
        lines.extend(f"         hermes config set {spec.config_key} {spec.name}" for spec in engines)
    lines.extend(f"     hermes config set {spec.config_key} {spec.name}" for spec in others)
    lines += [
        "2) Restart the gateway or Desktop app so long-running agents are rebuilt, then start a NEW session.",
        "3) Read the Phase 1 baseline:  cache-aware-context report",
        "4) Query the memory index:     cache-aware-context search \"<query>\"",
        "5) Revert any time:            hermes config set context.engine compressor   /   hermes config set memory.provider builtin",
    ]
    return "\n".join(lines)
