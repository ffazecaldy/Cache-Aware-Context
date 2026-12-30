"""End-to-end contract check through the REAL Hermes plugin loader (not part of pytest).

pytest runs in this project's venv where ``agent.context_engine`` does not exist; this script runs
under Hermes's OWN venv so the real ``ContextEngine`` ABC and ``plugins.context_engine`` loader are
exercised. It creates a throwaway HERMES_HOME, deploys the plugin there, drives the lifecycle with the
real host helpers (``bind_engine_host`` / ``observe_turn`` / ``start_engine_attempt``), checks the DB
rows and inspects what the general plugin scanner thinks of the manifest. Nothing is written outside
the temp dir; the Hermes installation is only read.

    "<HERMES_HOME>\\hermes-agent\\venv\\Scripts\\python.exe" scripts/verify_hermes_load.py \\
        --hermes-src "<HERMES_HOME>\\hermes-agent"

Exit code 0 = every check passed.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
ENGINE_NAME = "cache-aware-telemetry"

USAGE = {  # agent/turn_usage.py:199-208
    "prompt_tokens": 1234, "completion_tokens": 77, "total_tokens": 1311,
    "input_tokens": 234, "output_tokens": 77, "cache_read_tokens": 1000,
    "cache_write_tokens": 0, "reasoning_tokens": 12,
}
TURN_MESSAGES = [
    {"role": "system", "content": "You are Hermes."},
    {"role": "user", "content": "list the files"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"c{i}", "type": "function", "function": {"name": "terminal", "arguments": '{"command": "ls"}'}}
        for i in range(3)
    ]},
    {"role": "tool", "tool_call_id": "c0", "content": "a.py"},
    {"role": "assistant", "content": "done"},
]


class Checks:
    def __init__(self) -> None:
        self.rows: list[tuple[str, bool, str]] = []

    def check(self, name: str, ok: object, detail: str = "") -> bool:
        passed = bool(ok)
        self.rows.append((name, passed, detail))
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
        return passed

    def summary(self) -> int:
        failed = [r for r in self.rows if not r[1]]
        print(f"\n{len(self.rows) - len(failed)}/{len(self.rows)} checks passed")
        return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hermes-src", required=True, help="path to the hermes-agent source checkout")
    parser.add_argument("--keep", action="store_true", help="keep the temp HERMES_HOME")
    args = parser.parse_args()

    hermes_src = Path(args.hermes_src).resolve()
    if not (hermes_src / "plugins" / "context_engine" / "__init__.py").exists():
        print(f"not a hermes-agent checkout: {hermes_src}", file=sys.stderr)
        return 2

    tmp = Path(tempfile.mkdtemp(prefix="cac-verify-"))
    os.environ["HERMES_HOME"] = str(tmp)
    os.environ["CACHE_AWARE_CONTEXT_DB"] = str(tmp / "telemetry.db")
    # A temp HERMES_HOME "borrows" the checkout of the real data root, and Hermes's launch sync
    # (hermes_cli/venv_sync.py) then provisions a per-root runtime and RE-LAUNCHES the process into
    # it. This script must keep the interpreter it was started with (the one that will really run
    # the plugin), so: opt out of the lazy dependency preparation, and carry the marker the relaunch
    # child sets (the loop guard in _relaunch_target).
    os.environ["HERMES_DISABLE_LAZY_INSTALLS"] = "1"
    sys._hermes_relaunched = True  # type: ignore[attr-defined]
    (tmp / "config.yaml").write_text(
        f"context:\n  engine: {ENGINE_NAME}\nmodel:\n  default: glm-5.4\n  provider: zai\n", encoding="utf-8"
    )
    print(f"temp HERMES_HOME = {tmp}\npython = {sys.executable} ({sys.version.split()[0]})")

    sys.path.insert(0, str(hermes_src))
    sys.path.insert(0, str(REPO_SRC))
    checks = Checks()
    try:
        from cache_aware_context import __version__
        from cache_aware_context.plugin.deploy import deploy

        print("\n== 1. deploy ==")
        target = deploy(tmp)
        checks.check("deployed to $HERMES_HOME/plugins", target == tmp / "plugins" / ENGINE_NAME, str(target))

        print("\n== 2. real discovery (plugins.context_engine) ==")
        from plugins import context_engine as ce
        from agent.context_engine import ContextEngine, ContextOwner, EngineHost, OwnerRole

        checks.check("_is_context_engine_dir heuristic", ce._is_context_engine_dir(target))
        checks.check("find_engine_dir resolves", ce.find_engine_dir(ENGINE_NAME) == target)
        checks.check("name passes loader regex", ce._loader.plugin_child_dir(ce._CONTEXT_ENGINE_PLUGINS_DIR, ENGINE_NAME) is not None)
        checks.check("is_turned_off is False", ce.is_turned_off(ENGINE_NAME) is False)
        from hermes_cli.config import load_config_readonly
        checks.check("configured_engine reads config.yaml", ce.configured_engine(load_config_readonly()) == ENGINE_NAME)
        listed = ce.discover_context_engines()
        row = next((r for r in listed if r[0] == ENGINE_NAME), None)
        checks.check("discover_context_engines lists it as available", row is not None and row[2] is True, json.dumps(listed, default=str))
        print("   description:", (row[1] if row else None))

        print("\n== 3. real load ==")
        engine = ce.load_context_engine(ENGINE_NAME)
        checks.check("load_context_engine returns an instance", engine is not None)
        if engine is None:
            return checks.summary()
        checks.check("isinstance(engine, ContextEngine)", isinstance(engine, ContextEngine), type(engine).__module__)
        checks.check("engine.name", engine.name == ENGINE_NAME, engine.name)
        checks.check("bind_host overridden (host will bind)", type(engine).bind_host is not ContextEngine.bind_host)
        checks.check("select_context overridden (per-request timestamp)", type(engine).select_context is not ContextEngine.select_context)
        checks.check("on_turn_snapshot overridden", type(engine).on_turn_snapshot is not ContextEngine.on_turn_snapshot)
        checks.check("on_turn_complete NOT overridden (host skips it)", type(engine).on_turn_complete is ContextEngine.on_turn_complete)
        checks.check("compaction hooks overridden", type(engine).on_compaction_started is not ContextEngine.on_compaction_started)
        checks.check("vendored package under synthetic namespace", type(engine).__module__.startswith("_hermes_user_context_engine."), type(engine).__module__)

        print("\n== 4. lifecycle in host order (agent_init.py) ==")
        from agent.context_engine.host import bind_engine_host, observe_turn, start_engine_attempt
        try:
            from agent.conversation_loop import _engine_overrides_hook
        except Exception as exc:  # heavy import; the loop-guard check is optional
            print(f"   (agent.conversation_loop import skipped: {exc!r})")
            _engine_overrides_hook = None

        engine.update_model(model="glm-5.4", context_length=200_000,
                            base_url="https://api.z.ai/api/coding/paas/v4", provider="zai", api_mode="chat_completions")
        checks.check("update_model: context_length/threshold", engine.context_length == 200_000 and engine.threshold_tokens == 150_000,
                     f"ctx={engine.context_length} thr={engine.threshold_tokens}")
        checks.check("_engine_overrides_hook(select_context)", _engine_overrides_hook is None or _engine_overrides_hook(engine, "select_context") is True)
        checks.check("_engine_overrides_hook(on_turn_complete) False", _engine_overrides_hook is None or _engine_overrides_hook(engine, "on_turn_complete") is False)

        class Stock(ContextEngine):
            def __init__(self):
                self.last_prompt_tokens = 0
                self.compression_count = 0
                self.context_length = 200_000
                self.threshold_tokens = 150_000
                self.updates = 0
                self._context_probed = True  # ContextCompressor sets this in __init__ (context_compressor.py:2097)

            @property
            def name(self):
                return "stock"

            def update_from_response(self, usage):
                self.updates += 1
                self.last_prompt_tokens = int(usage.get("prompt_tokens") or 0)

            def should_compress(self, prompt_tokens=None):
                return self.last_prompt_tokens > self.threshold_tokens

            def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
                self.compression_count += 1
                return messages

            def get_status(self):
                return {"last_prompt_tokens": self.last_prompt_tokens, "threshold_tokens": self.threshold_tokens}

        class AgentStub:  # plain class: supports the weak reference bind_engine_host takes
            pass

        agent = AgentStub()
        agent.__dict__.update(
            model="glm-5.4", provider="zai", api_mode="chat_completions",
            base_url="https://api.z.ai/api/coding/paas/v4", quiet_mode=True, session_id="sess-1", platform="cli",
            context_compressor=engine, _parent_session_id=None, _delegate_depth=0, _memory_write_origin="",
            _context_engine_host=None, _pending_context_engine_compression_notification=None,
        )
        bind_engine_host(agent, lambda owner: Stock())
        stock = engine.__dict__.get("_stock")
        checks.check("bind_engine_host -> engine.bind_host -> stock built", isinstance(stock, Stock) and agent._context_engine_host is not None)
        engine.on_session_start("sess-1", hermes_home=str(tmp), platform="cli", model="glm-5.4",
                                context_length=200_000, conversation_id=None)
        request = [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]
        checks.check("select_context returns None (request untouched)", engine.select_context(request, budget_tokens=200_000) is None)
        engine.update_from_response(USAGE)
        checks.check("update_from_response delegated to stock", stock.updates == 1 and engine.last_prompt_tokens == 1234)
        setattr(engine, "_context_probed", False)
        checks.check("host-style private write forwards to stock", stock._context_probed is False and "_context_probed" not in vars(engine))

        observe_turn(engine, TURN_MESSAGES, USAGE, turn_id="turn-1", api_call_count=1)
        attempt = start_engine_attempt(agent, TURN_MESSAGES, attempt_id="att-1", trigger="auto", approx_tokens=150_000, focus_topic=None)
        checks.check("start_engine_attempt delivered on_compaction_started", attempt is not None)
        out = engine.compress(TURN_MESSAGES, current_tokens=150_000)
        attempt.finish(committed=True, session_id="sess-1")
        checks.check("compress delegated to stock", out is TURN_MESSAGES and engine.compression_count == 1 and stock.compression_count == 1)
        clone = engine.clone_for_agent()
        checks.check("clone_for_agent: new ContextEngine instance", clone is not engine and isinstance(clone, ContextEngine) and clone.name == engine.name)
        engine.on_session_end("sess-1", TURN_MESSAGES)
        status = engine.get_status()
        checks.check("get_status carries engine + telemetry", status.get("engine") == ENGINE_NAME and "telemetry" in status, json.dumps(status.get("telemetry"), default=str))
        engine.close()
        clone.close()

        print("\n== 5. telemetry rows ==")
        db = tmp / "telemetry.db"
        conn = sqlite3.connect(db)
        conn.row_factory = sqlite3.Row
        sessions = conn.execute("SELECT * FROM sessions").fetchall()
        calls = conn.execute("SELECT * FROM api_calls").fetchall()
        turns = conn.execute("SELECT * FROM turns").fetchall()
        compactions = conn.execute("SELECT * FROM compactions").fetchall()
        warnings = conn.execute("SELECT * FROM loop_warnings").fetchall()
        checks.check("sessions row", len(sessions) == 1 and sessions[0]["session_id"] == "sess-1"
                     and sessions[0]["hermes_home"] == str(tmp) and sessions[0]["model"] == "glm-5.4"
                     and sessions[0]["engine_version"] == __version__ and sessions[0]["ended_at"] is not None,
                     json.dumps({k: sessions[0][k] for k in ("session_id", "model", "platform", "api_call_count", "turn_count", "message_count")}) if sessions else "none")
        checks.check("api_calls row from usage_dict", len(calls) == 1 and calls[0]["cached_tokens"] == 1000
                     and calls[0]["input_tokens"] == 234 and calls[0]["reasoning_tokens"] == 12
                     and calls[0]["latency_ms"] is not None and calls[0]["cache_hit_ratio"] == 1000 / 1234,
                     dict(calls[0]) if calls else "none")
        checks.check("turns row: 3 identical tool calls -> consecutive_run", len(turns) == 1 and turns[0]["tool_call_count"] == 3
                     and turns[0]["max_consecutive_run"] == 3 and turns[0]["loop_warning"] == "consecutive_run"
                     and calls[0]["turn_row"] == turns[0]["id"],
                     dict(turns[0]) if turns else "none")
        checks.check("loop_warnings row", len(warnings) == 1 and warnings[0]["kind"] == "consecutive_run")
        checks.check("compactions row committed", len(compactions) == 1 and compactions[0]["committed"] == 1 and compactions[0]["attempt_id"] == "att-1")
        conn.close()

        print("\n== 6. general plugin scanner (informational) ==")
        try:
            from hermes_cli.plugins import get_plugin_context_engine, get_plugin_manager
            manager = get_plugin_manager()
            manager.discover_and_load(force=True)
            entries = [p for p in manager.list_plugins() if ENGINE_NAME in json.dumps(p, default=str)]
            print("   list_plugins entry:", json.dumps(entries, default=str, indent=2) if entries else "(not listed)")
            checks.check("general plugin system did NOT register a second engine", get_plugin_context_engine() is None)
        except Exception as exc:  # informational only
            print(f"   scanner probe skipped: {exc!r}")

        print("\n== 7. hermes plugins validate (informational) ==")
        try:
            hermes_exe = hermes_src / "venv" / "Scripts" / "hermes.exe"
            if hermes_exe.exists():
                proc = subprocess.run([str(hermes_exe), "plugins", "validate", str(target)], capture_output=True, text=True, timeout=120)
                print("   exit:", proc.returncode)
                print("   " + (proc.stdout or proc.stderr).strip().replace("\n", "\n   ")[:2000])
            else:
                print("   hermes.exe not found next to the venv; skipped")
        except Exception as exc:
            print(f"   validate skipped: {exc!r}")

        return checks.summary()
    finally:
        if args.keep:
            print(f"\nkept {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
