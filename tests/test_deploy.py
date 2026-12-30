"""Deployer: self-contained plugin directories, loader semantics, safety, instructions."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from cache_aware_context.plugin.deploy import (
    ENGINE_PLUGIN, FULL_PLUGIN, MARKER, MEMORY_PLUGIN, PLUGINS, DeployError, deploy, deploy_one, enable_instructions,
    plugin_target_dir, resolve_hermes_home,
)


def test_resolve_hermes_home(monkeypatch, tmp_path):
    assert resolve_hermes_home(tmp_path / "x") == tmp_path / "x"
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hh"))
    assert resolve_hermes_home() == tmp_path / "hh"
    monkeypatch.delenv("HERMES_HOME")
    assert resolve_hermes_home() == Path.home() / ".hermes"


def test_plugin_specs():
    assert [s.name for s in PLUGINS] == ["cache-aware-telemetry", "cache-aware-context", "cache-aware-memory"]
    assert ENGINE_PLUGIN.config_key == FULL_PLUGIN.config_key == "context.engine" and MEMORY_PLUGIN.config_key == "memory.provider"
    assert MARKER == "register_context_engine" and FULL_PLUGIN.marker == "register_context_engine" and MEMORY_PLUGIN.marker == "register_memory_provider"


def test_deploy_writes_self_contained_plugin_dirs(tmp_path):
    targets = deploy(tmp_path)
    names = ["cache-aware-telemetry", "cache-aware-context", "cache-aware-memory"]
    assert targets == [tmp_path / "plugins" / n for n in names]
    assert plugin_target_dir(tmp_path) == targets[0] and plugin_target_dir(tmp_path, MEMORY_PLUGIN) == targets[2]
    for target, module in zip(targets, ("engine", "cache_aware_engine", "memory_provider")):
        init_text = (target / "__init__.py").read_text(encoding="utf-8")
        # loader heuristics (plugins/context_engine, plugins/memory): first 8 KB mention the registration call
        assert "def register(ctx):" in init_text and "cache_aware_context.plugin." + module in init_text
        manifest = (target / "plugin.yaml").read_text(encoding="utf-8")
        assert f"name: {target.name}" in manifest and "kind: exclusive" in manifest
        pkg = target / "cache_aware_context"
        assert (pkg / "plugin" / "engine.py").exists() and (pkg / "plugin" / "cache_aware_engine.py").exists() and (pkg / "plugin" / "memory_provider.py").exists()
        assert (pkg / "retrieval" / "bm25.py").exists() and (pkg / "packer" / "prefix_packer.py").exists() and not (pkg / "hermes_plugin").exists()
        assert not list(pkg.rglob("__pycache__")) and not list(pkg.rglob("*.pyc"))
    assert deploy(tmp_path) == targets  # idempotent redeploy
    instructions = enable_instructions(tmp_path)
    assert instructions.count("hermes config set context.engine cache-aware-telemetry") == 1
    assert instructions.count("hermes config set context.engine cache-aware-context") == 1
    assert instructions.count("hermes config set memory.provider cache-aware-memory") == 1
    assert "choose ONE" in instructions and str(tmp_path / "config.yaml") in instructions and "context.engine compressor" in instructions


def test_deploy_single_spec(tmp_path):
    assert deploy_one(MEMORY_PLUGIN, tmp_path) == tmp_path / "plugins" / "cache-aware-memory"
    assert not (tmp_path / "plugins" / "cache-aware-telemetry").exists()


def _register_shell(name: str) -> None:
    """What plugins.plugin_loader.register_synthetic_package(name, []) does: empty package shells
    for the dotted synthetic namespace and each missing ancestor (relative imports need them)."""
    if name in sys.modules:
        return
    parent = name.rpartition(".")[0]
    if parent:
        _register_shell(parent)
    spec = importlib.machinery.ModuleSpec(name, None, is_package=True)
    spec.submodule_search_locations = []
    sys.modules[name] = importlib.util.module_from_spec(spec)


def _load_like_plugin_loader(target: Path, module_name: str):
    """What plugins.plugin_loader._load_plugin_module_locked does: synthetic shells, then a package
    spec from __init__.py with the plugin dir as search location, published before exec."""
    namespace = module_name.rpartition(".")[0]
    _register_shell(namespace)
    spec = importlib.util.spec_from_file_location(module_name, target / "__init__.py",
                                                  submodule_search_locations=[str(target)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("spec, namespace, ctx_attr", [
    (ENGINE_PLUGIN, "_cac_test_user_context_engine.p0123456789abcdef", "register_context_engine"),
    (FULL_PLUGIN, "_cac_test_user_context_engine.p0123456789abcdef", "register_context_engine"),
    (MEMORY_PLUGIN, "_cac_test_user_memory.p0123456789abcdef", "register_memory_provider"),
])
def test_deployed_plugins_register_under_synthetic_namespace(tmp_path, spec, namespace, ctx_attr):
    target = deploy_one(spec, tmp_path)
    name = f"{namespace}.{spec.name}"
    try:
        module = _load_like_plugin_loader(target, name)
        assert hasattr(module, "register")

        class Ctx:
            provider = None

            def __getattr__(self, item):
                if item == ctx_attr:
                    return lambda instance: setattr(self, "provider", instance)
                raise AttributeError(item)

        ctx = Ctx()
        module.register(ctx)
        assert ctx.provider is not None
        leaf = {ENGINE_PLUGIN.name: "engine", FULL_PLUGIN.name: "cache_aware_engine", MEMORY_PLUGIN.name: "memory_provider"}[spec.name]
        expected = f"{name}.cache_aware_context.plugin.{leaf}"
        assert type(ctx.provider).__module__ == expected  # the VENDORED copy, not the repo package
        assert ctx.provider.name == spec.name
        sibling = importlib.import_module(f"{name}.cache_aware_context.packer.prefix_packer")
        assert hasattr(sibling, "knapsack_select")
    finally:
        for key in [k for k in sys.modules if k == name or k.startswith(name + ".") or k.startswith(name.rpartition(".")[0])]:
            del sys.modules[key]


def test_deploy_refuses_foreign_directory_unless_forced(tmp_path):
    target = plugin_target_dir(tmp_path)
    target.mkdir(parents=True)
    (target / "__init__.py").write_text("def register(ctx):\n    ctx.register_tool('x')\n", encoding="utf-8")
    with pytest.raises(DeployError):
        deploy(tmp_path)
    assert (target / "__init__.py").read_text().startswith("def register(ctx):")  # untouched
    assert deploy_one(ENGINE_PLUGIN, tmp_path, force=True) == target
    assert MARKER in (target / "__init__.py").read_text(encoding="utf-8")
