"""Install the Phase 1 plugin into a Hermes home.

Hermes discovers user context engines in ``$HERMES_HOME/plugins/<name>/`` when ``context.engine``
names them (plugins/context_engine/__init__.py). Under the default ``plugins.isolation: in_process``
the plugin is imported *inside* the Hermes process from Hermes's own venv, so the plugin directory
must be self-contained: ``deploy`` vendors a copy of ``cache_aware_context`` next to a thin
``__init__.py`` whose ``register(ctx)`` calls ``ctx.register_context_engine(...)``.

Re-run ``deploy`` after changing the package (the copy is refreshed in place).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from .engine import ENGINE_NAME

#: Directory name under ``$HERMES_HOME/plugins/``; also the ``context.engine`` value.
PLUGIN_DIR_NAME = ENGINE_NAME
PLUGIN_NAME = PLUGIN_DIR_NAME
#: Must appear in the deployed ``__init__.py`` so the loader recognises a context engine directory.
MARKER = "register_context_engine"


class DeployError(RuntimeError):
    """Refused to overwrite a plugin directory that is not ours."""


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


def plugin_target_dir(hermes_home: str | Path | None = None) -> Path:
    return resolve_hermes_home(hermes_home) / "plugins" / PLUGIN_DIR_NAME


def _is_ours(init_file: Path) -> bool:
    try:
        return MARKER in init_file.read_text(encoding="utf-8-sig")
    except OSError:
        return False


def deploy(hermes_home: str | Path | None = None, *, force: bool = False) -> Path:
    """Copy the plugin into ``$HERMES_HOME/plugins/cache-aware-telemetry/`` and return that path."""
    src_pkg = package_source_dir()
    target = plugin_target_dir(hermes_home)
    init_file = target / "__init__.py"
    if init_file.exists() and not _is_ours(init_file) and not force:
        raise DeployError(
            f"{target} exists and is not a {PLUGIN_DIR_NAME} plugin; pass force=True to replace it"
        )
    template_dir = src_pkg / "hermes_plugin"
    target.mkdir(parents=True, exist_ok=True)
    pkg_copy = target / "cache_aware_context"
    if pkg_copy.exists():
        shutil.rmtree(pkg_copy)
    shutil.copytree(
        src_pkg, pkg_copy,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "hermes_plugin"),
    )
    shutil.copyfile(template_dir / "__init__.py", init_file)
    shutil.copyfile(template_dir / "plugin.yaml", target / "plugin.yaml")
    return target


def enable_instructions(hermes_home: str | Path | None = None) -> str:
    """Exact commands that activate the deployed plugin (config change only; takes effect next session)."""
    home = resolve_hermes_home(hermes_home)
    config = home / "config.yaml"
    return (
        f"1) Activate (one line in {config}):\n"
        f"     hermes config set context.engine {PLUGIN_NAME}\n"
        f"   or edit the file and add:\n"
        f"     context:\n"
        f"       engine: {PLUGIN_NAME}\n"
        f"2) Start a new session (CLI: /reset or relaunch; Desktop: new chat) and use Hermes normally.\n"
        f"3) Read the baseline:  cache-aware-context report   (or: python -m cache_aware_context report)\n"
        f"4) Revert any time:    hermes config set context.engine compressor"
    )
