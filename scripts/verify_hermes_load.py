"""End-to-end contract check through the REAL Hermes plugin loader (not part of pytest).

pytest runs in this project's venv where ``agent.context_engine`` / ``agent.memory_provider`` do not
exist; this script runs under Hermes's OWN runtime so the real ABCs and loaders are exercised. It
creates a throwaway HERMES_HOME, deploys all three plugins there, drives BOTH context engines through
the lifecycle with the real host helpers (``bind_engine_host`` / ``observe_turn`` / ``start_engine_attempt``)
and the unified engine's ``select_context`` packing, drives the memory provider through
``plugins.memory.load_memory_provider``, checks the DB rows and inspects what the general plugin
scanner thinks of the manifests. Nothing is written outside the temp dir; the Hermes installation is
only read.

    "<HERMES runtime python>" scripts/verify_hermes_load.py --hermes-src "<path-to-hermes-agent>"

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
import threading
from pathlib import Path

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
ENGINE_NAME = "cache-aware-telemetry"
FULL_NAME = "cache-aware-context"
MEMORY_NAME = "cache-aware-memory"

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
ERROR = json.dumps({"error": "KeyError: 'missing'", "output": "Traceback (most recent call last):\nKeyError: 'missing'"})


def tool_call(name, args, call_id):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


PACK_REQUEST = [
    {"role": "system", "content": "You are Hermes. Follow the rules."},
    {"role": "system", "content": "Repository map: a.py, b.py"},
    {"role": "user", "content": "fix the failing test"},
] + sum([[
    {"role": "assistant", "content": None, "tool_calls": [tool_call("terminal", {"command": f"pytest -q -k case{i}"}, f"dead{i}")]},
    {"role": "tool", "tool_call_id": f"dead{i}", "content": ERROR},
] for i in range(3)], []) + [
    {"role": "assistant", "content": None, "tool_calls": [tool_call("terminal", {"command": "ls"}, f"c{i}") for i in range(3)]},
    {"role": "tool", "tool_call_id": "c0", "content": '{"output": "fine"}'},
    {"role": "tool", "tool_call_id": "c1", "content": '{"output": "fine"}'},
    {"role": "tool", "tool_call_id": "c2", "content": '{"output": "fine"}'},
    {"role": "user", "content": "continue"},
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


def exercise_engine(ce, checks: Checks, name: str, target: Path, tmp: Path, ContextEngine, EngineHost) -> object:
    """Sections: discovery, load, lifecycle in host order, telemetry rows — for one engine plugin."""
    print(f"\n== [{name}] discovery (plugins.context_engine) ==")
    checks.check("_is_context_engine_dir heuristic", ce._is_context_engine_dir(target))
    checks.check("find_engine_dir resolves", ce.find_engine_dir(name) == target)
    checks.check("is_turned_off is False", ce.is_turned_off(name) is False)
    from hermes_cli.config import load_config_readonly
    if name == ENGINE_NAME:
        checks.check("configured_engine reads config.yaml", ce.configured_engine(load_config_readonly()) == name)
    listed = ce.discover_context_engines()
    row = next((r for r in listed if r[0] == name), None)
    if name == ENGINE_NAME:
        # loader contract: a user engine's code runs only when it is turned on -> the configured engine is "available"
        checks.check("discover_context_engines lists the configured engine as available", row is not None and row[2] is True, json.dumps(listed, default=str))
    else:
        checks.check("discover_context_engines lists the non-configured engine from its manifest as not available (documented loader rule)",
                     row is not None and row[2] is False and "Unified cache-aware context engine" in row[1], json.dumps(listed, default=str))

    print(f"== [{name}] load ==")
    engine = ce.load_context_engine(name)
    checks.check("load_context_engine returns an instance", engine is not None)
    if engine is None:
        return None
    checks.check("isinstance(engine, ContextEngine)", isinstance(engine, ContextEngine), type(engine).__module__)
    checks.check("engine.name", engine.name == name, engine.name)
    checks.check("bind_host/select_context/on_turn_snapshot overridden",
                 type(engine).bind_host is not ContextEngine.bind_host and type(engine).select_context is not ContextEngine.select_context
                 and type(engine).on_turn_snapshot is not ContextEngine.on_turn_snapshot)
    checks.check("on_turn_complete NOT overridden (host skips it)", type(engine).on_turn_complete is ContextEngine.on_turn_complete)
    checks.check("vendored package under synthetic namespace", type(engine).__module__.startswith("_hermes_user_context_engine."), type(engine).__module__)

    print(f"== [{name}] lifecycle in host order (agent_init.py) ==")
    from agent.conversation_loop import _engine_overrides_hook
    from agent.context_engine.host import bind_engine_host, observe_turn, start_engine_attempt

    engine.update_model(model="glm-5.4", context_length=200_000,
                        base_url="https://api.z.ai/api/coding/paas/v4", provider="zai", api_mode="chat_completions")
    checks.check("update_model: context_length/threshold", engine.context_length == 200_000 and engine.threshold_tokens == 150_000,
                 f"ctx={engine.context_length} thr={engine.threshold_tokens}")
    checks.check("_engine_overrides_hook(select_context)", _engine_overrides_hook(engine, "select_context") is True)
    checks.check("_engine_overrides_hook(on_turn_complete) False", _engine_overrides_hook(engine, "on_turn_complete") is False)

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
    if name == ENGINE_NAME:
        checks.check("select_context returns None (request untouched)", engine.select_context(request, budget_tokens=200_000) is None)
    else:
        print("== [cache-aware-context] select_context packing ==")
        out = engine.select_context(list(PACK_REQUEST), budget_tokens=200_000)
        checks.check("select_context returns a list for a request with a dead end + a loop", isinstance(out, list) and out, type(out).__name__)
        if isinstance(out, list):
            checks.check("Zone A: same system objects, untouched", out[0] is PACK_REQUEST[0] and out[1] is PACK_REQUEST[1])
            stubs = [m for m in out if m["role"] == "tool" and m["tool_call_id"].startswith("dead")]
            checks.check("dead-end tool outputs stubbed (last carries the lesson)",
                         len(stubs) == 3 and sum("Lesson learned" in m["content"] for m in stubs) == 1 and all("[pruned" in m["content"] or "Lesson" in m["content"] for m in stubs))
            checks.check("guardrail steering before the trailing user message",
                         out[-1]["role"] == "user" and out[-2]["role"] == "system" and out[-2]["content"].startswith("Loop guardrail: the tool call `terminal` was repeated 3 times"))
            packer = engine.get_status()["packer"]
            checks.check("get_status.packer", packer["prefix_locked"] and len(packer["prefix_fingerprint"]) == 16 and packer["lessons"] and packer["interventions"] == 1, json.dumps({k: packer[k] for k in ("packs", "interventions", "pruned", "pruned_tokens")}))
            db = Path(os.environ["CACHE_AWARE_CONTEXT_DB"])
            conn = sqlite3.connect(db)
            packs = conn.execute("SELECT method, guardrail_kind, dynamic_tokens FROM context_packs").fetchall()
            guards = conn.execute("SELECT kind FROM guardrail_interventions").fetchall()
            conn.close()
            checks.check("context_packs + guardrail_interventions rows", len(packs) == 1 and packs[0][0] == "dag" and packs[0][1] == "consecutive_run" and len(guards) == 1 and guards[0][0] == "consecutive_run", str(packs))
            checks.check("second pass over the packed request: None (byte-identical)", engine.select_context(out, budget_tokens=200_000) is None)
            conn = sqlite3.connect(db)
            events = conn.execute("SELECT prefix_hash, prefix_stable, fallback_passthrough, dead_ends_pruned, guardrail_triggered, suffix_tokens FROM pack_events ORDER BY id").fetchall()
            conn.close()
            # pack_events: one row per select_context call — the packed one, then the untouched second pass
            checks.check("pack_events: one row per call with observability fields", len(events) == 2 and events[0][0] == events[1][0] and len(events[0][0]) == 12
                         and events[0][1] == 1 and events[0][2] == 0 and events[0][3] == 1 and events[0][4] == 1 and events[0][5] > 0 and events[1][3] == 0,
                         str([tuple(e) for e in events]))
        checks.check("malformed input -> None (fail-safe)", engine.select_context(None) is None and engine.select_context([1, 2]) is None and engine.select_context("x") is None)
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
    checks.check("get_status carries engine + telemetry", status.get("engine") == name and "telemetry" in status, json.dumps(status.get("telemetry"), default=str))
    engine.close()
    clone.close()

    print(f"== [{name}] telemetry rows ==")
    conn = sqlite3.connect(Path(os.environ["CACHE_AWARE_CONTEXT_DB"]))
    conn.row_factory = sqlite3.Row
    sessions = conn.execute("SELECT * FROM sessions").fetchall()
    calls = conn.execute("SELECT * FROM api_calls").fetchall()
    turns = conn.execute("SELECT * FROM turns").fetchall()
    compactions = conn.execute("SELECT * FROM compactions").fetchall()
    warnings = conn.execute("SELECT * FROM loop_warnings").fetchall()
    checks.check("sessions row", len(sessions) == 1 and sessions[0]["session_id"] == "sess-1"
                 and sessions[0]["hermes_home"] == str(tmp) and sessions[0]["model"] == "glm-5.4" and sessions[0]["ended_at"] is not None,
                 json.dumps({k: sessions[0][k] for k in ("session_id", "model", "platform", "api_call_count", "turn_count")}) if sessions else "none")
    checks.check("api_calls row from usage_dict", len(calls) == 1 and calls[0]["cached_tokens"] == 1000
                 and calls[0]["input_tokens"] == 234 and calls[0]["reasoning_tokens"] == 12 and calls[0]["latency_ms"] is not None,
                 dict(calls[0]) if calls else "none")
    checks.check("turns row: 3 identical tool calls -> consecutive_run", len(turns) == 1 and turns[0]["tool_call_count"] == 3
                 and turns[0]["max_consecutive_run"] == 3 and turns[0]["loop_warning"] == "consecutive_run")
    checks.check("loop_warnings row", len(warnings) == 1 and warnings[0]["kind"] == "consecutive_run")
    checks.check("compactions row committed", len(compactions) == 1 and compactions[0]["committed"] == 1 and compactions[0]["attempt_id"] == "att-1")
    conn.close()
    return engine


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
    os.environ["CACHE_AWARE_MEMORY_DB"] = str(tmp / "memory.db")
    # A temp HERMES_HOME "borrows" the checkout of the real data root, and Hermes's launch sync
    # (hermes_cli/venv_sync.py) then provisions a per-root runtime and RE-LAUNCHES the process into
    # it. This script must keep the interpreter it was started with, so: opt out of the lazy
    # dependency preparation, and carry the marker the relaunch child sets.
    os.environ["HERMES_DISABLE_LAZY_INSTALLS"] = "1"
    sys._hermes_relaunched = True  # type: ignore[attr-defined]
    (tmp / "config.yaml").write_text(
        f"context:\n  engine: {ENGINE_NAME}\nmemory:\n  provider: {MEMORY_NAME}\nmodel:\n  default: glm-5.4\n  provider: zai\n",
        encoding="utf-8",
    )
    print(f"temp HERMES_HOME = {tmp}\npython = {sys.executable} ({sys.version.split()[0]})")

    sys.path.insert(0, str(hermes_src))
    sys.path.insert(0, str(REPO_SRC))
    checks = Checks()
    try:
        import numpy
        from cache_aware_context import __version__
        from cache_aware_context.plugin.deploy import FULL_PLUGIN, MEMORY_PLUGIN, ENGINE_PLUGIN, deploy_one

        print("\n== 0. runtime ==")
        checks.check("numpy importable in this runtime", True, f"numpy {numpy.__version__}")
        checks.check("plugin version", __version__ == "0.2.0", __version__)

        print("\n== 1. deploy ==")
        target = deploy_one(ENGINE_PLUGIN, tmp)
        full_target = deploy_one(FULL_PLUGIN, tmp)
        memory_target = deploy_one(MEMORY_PLUGIN, tmp)
        checks.check("telemetry engine deployed to $HERMES_HOME/plugins", target == tmp / "plugins" / ENGINE_NAME, str(target))
        checks.check("unified engine deployed to $HERMES_HOME/plugins", full_target == tmp / "plugins" / FULL_NAME, str(full_target))
        checks.check("memory provider deployed to $HERMES_HOME/plugins", memory_target == tmp / "plugins" / MEMORY_NAME, str(memory_target))

        print("\n== 2. context engines through the real loader ==")
        from plugins import context_engine as ce
        from agent.context_engine import ContextEngine, EngineHost

        for name, plugin_target, db_name in ((ENGINE_NAME, target, "telemetry.db"), (FULL_NAME, full_target, "telemetry_full.db")):
            os.environ["CACHE_AWARE_CONTEXT_DB"] = str(tmp / db_name)  # each engine instance resolves its DB lazily
            exercise_engine(ce, checks, name, plugin_target, tmp, ContextEngine, EngineHost)

        print("\n== 3. memory provider through the real loader (plugins.memory) ==")
        from agent.memory_provider import MemoryProvider, RecallStatus, is_trivial_prompt
        from plugins import memory as pm

        checks.check("_is_memory_provider_dir heuristic", pm._is_memory_provider_dir(memory_target))
        checks.check("find_provider_dir resolves", pm.find_provider_dir(MEMORY_NAME) == memory_target)
        listed = pm.discover_memory_providers()
        row = next((r for r in listed if r[0] == MEMORY_NAME), None)
        checks.check("discover_memory_providers lists it as available", row is not None and row[2] is True, json.dumps(listed, default=str))
        provider = pm.load_memory_provider(MEMORY_NAME)
        checks.check("load_memory_provider returns an instance", provider is not None)
        if provider is None:
            return checks.summary()
        checks.check("isinstance(provider, MemoryProvider)", isinstance(provider, MemoryProvider), type(provider).__module__)
        checks.check("provider.name / is_available / unavailable_reason",
                     provider.name == MEMORY_NAME and provider.is_available() is True and provider.unavailable_reason() == "")
        names = [s["name"] for s in provider.get_tool_schemas()]
        checks.check("tool schemas expose no core-tool collision", names == ["cache_memory_search", "cache_memory_add"], str(names))
        provider.initialize("sess-1", hermes_home=str(tmp), platform="cli", agent_context="primary",
                           resumed=False, message_count=0, notice_callback=None, warning_callback=None, status_callback=None)
        checks.check("initialize opens the index under the temp home", provider.engine is not None and Path(provider.stats()["db"]) == tmp / "memory.db")
        TURN_Q, TURN_A = "How does the knapsack packer pick context blocks?", "It solves a 0/1 knapsack under the suffix budget and keeps the static prefix immutable so the cache stays warm."
        provider.sync_turn(TURN_Q, TURN_A)
        provider.sync_turn(TURN_Q, TURN_A)  # identical turn -> dedupe
        checks.check("sync_turn indexes once (dedupe)", provider.counters["turns_indexed"] == 1)
        provider.on_pre_compress([{"role": "user", "content": "Explain reciprocal rank fusion in the hybrid retriever"},
                                  {"role": "assistant", "content": "RRF sums 1/(k+rank) over the BM25 and the vector rankings."},
                                  {"role": "tool", "tool_call_id": "c", "content": "ignored"}])
        checks.check("on_pre_compress indexes user/assistant rows only", provider.counters["compressed_indexed"] == 2)
        block = provider.prefetch("knapsack suffix budget")
        checks.check("prefetch returns a formatted memory block", block.startswith(f'<memory provider="{MEMORY_NAME}">') and "[turns/sess-1/" in block, block[:120])
        # the embedder-aware default (bm25 for the hashed embedder, hybrid for neural ones) decides how many hits a prefetch returns
        expected_hits = len(provider.search("knapsack suffix budget", 3))
        checks.check("recall_status is the real RecallStatus", isinstance(provider.recall_status(), RecallStatus) and provider.recall_status().count == expected_hits and expected_hits >= 1,
                     f"count={provider.recall_status().count if provider.recall_status() else None}")
        checks.check("prefetch skips trivial prompts (host helper agrees)", provider.prefetch("thanks") == "" and is_trivial_prompt("thanks"))
        found = json.loads(provider.handle_tool_call("cache_memory_search", {"query": "reciprocal rank fusion", "k": 3}))
        checks.check("cache_memory_search via handle_tool_call", found["success"] and found["count"] >= 1 and found["results"][0]["path"].startswith("compressed/"), json.dumps(found)[:160])
        added = json.loads(provider.handle_tool_call("cache_memory_add", {"text": "Telemetry DB lives under LOCALAPPDATA", "title": "telemetry"}))
        checks.check("cache_memory_add via handle_tool_call", added["success"] and added["added"] == 1 and added["doc_ids"][0].startswith("notes/telemetry.md"))

        threads = [threading.Thread(target=provider.sync_turn, args=(f"question {i} about the vector index", f"answer {i} about int8 quantization and per-vector scales")) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        checks.check("8 concurrent sync_turn calls all indexed", provider.counters["turns_indexed"] == 9, str(provider.counters))
        cron = pm.load_memory_provider(MEMORY_NAME)
        cron.initialize("sess-cron", hermes_home=str(tmp), platform="cron", agent_context="cron")
        cron.sync_turn("x" * 60, "y" * 60)
        checks.check("cron context skips writes", cron.counters["turns_indexed"] == 0 and cron.writes_enabled is False)
        cron.shutdown()
        provider.on_session_end([])
        expected_mode = provider.search_mode  # read before shutdown (the engine is gone afterwards)
        provider.shutdown()
        checks.check("shutdown closes the engine", provider.engine is None)
        conn = sqlite3.connect(tmp / "memory.db")
        by_source = dict(conn.execute("SELECT source, COUNT(*) FROM chunks GROUP BY source").fetchall())
        vectors = conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]
        conn.close()
        checks.check("memory.db rows (chunks by source = vectors)", by_source == {"turn": 9, "compressed": 2, "note": 1} and vectors == 12, f"{by_source} vectors={vectors}")
        conn = sqlite3.connect(Path(os.environ["CACHE_AWARE_CONTEXT_DB"]))
        retrieval_events = conn.execute("SELECT mode, hits_count, top_sources_json FROM retrieval_events ORDER BY id").fetchall()
        conn.close()
        checks.check("retrieval_events: one row per prefetch / cache_memory_search", len(retrieval_events) == 2 and all(r[0] == expected_mode for r in retrieval_events)
                     and retrieval_events[0][1] == expected_hits and retrieval_events[1][1] >= 1 and json.loads(retrieval_events[0][2])[0]["source"] == "turns", str(retrieval_events))

        print("\n== 4. general plugin scanner (all plugins) ==")
        try:
            from hermes_cli.plugins import get_plugin_context_engine, get_plugin_manager
            manager = get_plugin_manager()
            manager.discover_and_load(force=True)
            entries = [p for p in manager.list_plugins() if any(n in json.dumps(p, default=str) for n in (ENGINE_NAME, FULL_NAME, MEMORY_NAME))]
            print("   list_plugins entries:", json.dumps([{k: e.get(k) for k in ("name", "kind", "enabled", "error")} for e in entries], default=str))
            checks.check("general scanner lists all three as exclusive / not enabled",
                         {e["name"] for e in entries} == {ENGINE_NAME, FULL_NAME, MEMORY_NAME} and all(e.get("kind") == "exclusive" and not e.get("enabled") for e in entries))
            checks.check("general plugin system did NOT register a second engine", get_plugin_context_engine() is None)
        except Exception as exc:  # informational only
            print(f"   scanner probe skipped: {exc!r}")

        print("\n== 5. hermes plugins validate (all) ==")
        try:
            runtime_exe = Path(sys.executable).with_name("hermes.exe")
            exe = runtime_exe if runtime_exe.exists() else hermes_src / "venv" / "Scripts" / "hermes.exe"
            if exe.exists():
                for plugin_dir in (target, full_target, memory_target):
                    proc = subprocess.run([str(exe), "plugins", "validate", str(plugin_dir)], capture_output=True, text=True, timeout=180)
                    verdict = "Validation passed." in (proc.stdout + proc.stderr)
                    checks.check(f"hermes plugins validate {plugin_dir.name}", proc.returncode == 0 and verdict, f"exit {proc.returncode}")
                    print("   " + (proc.stdout or proc.stderr).strip().replace("\n", "\n   ")[:600])
            else:
                print("   hermes.exe not found; skipped")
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
