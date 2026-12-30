# Hermes plugin contract — verified against the local installation

Everything below was **read from source** in the local hermes-agent checkout and **exercised through
the real loader** by `scripts/verify_hermes_load.py` (33/33 checks, see §9). Nothing is inferred
from docs alone. Line numbers refer to the checkout at the time of writing.

## 0. Source of truth and runtime facts (as verified on the author's machine; placeholders, no local paths)

| Fact | Value | How verified |
|---|---|---|
| Checkout (read-only for this project) | `<path-to-hermes-agent>` (the local hermes-agent source checkout) | `pip show hermes-agent` → editable location |
| Git HEAD | `a6a705983d` (2026-12-19) | `git log -1` in the checkout |
| Version labels | `pyproject.toml` 1.0.6 · `install-stamp.json` displayVersion 1.0.8 · dev-venv dist metadata 0.21.3 (stale) | files + `importlib.metadata.version` |
| `HERMES_HOME` (active profile `default`) | `$HERMES_HOME` | `hermes config path`, `echo $HERMES_HOME` |
| `config.yaml` | `$HERMES_HOME/config.yaml` — **no `context:` section** (built-in compressor), no `plugins.isolation` (→ `in_process`), model `glm-5.4` / provider `zai` / `api_mode: chat_completions` | `grep` of the file |
| User plugin directory | `$HERMES_HOME/plugins/` (exists; `user_plugins_dir()` in `plugins/plugin_loader.py:102`) | `ls` |
| **Runtime interpreter that runs in-process plugins** | `$HERMES_HOME/installs/<install-id>/environments/<runtime-hash>/venv` → **Python 3.14.9, numpy 2.5.5** | launcher `bin\hermes.cmd` → bundled Python bootstrap → isolated runtime; `python -c "import numpy"` |
| Dev venv (not what sessions run) | `hermes-agent\venv` → Python 3.11.15, numpy 2.4.6, sqlite 3.53.1 | `venv\Scripts\python.exe --version` |
| Isolation default | `in_process` (`hermes_cli/plugin_isolation.py:110 isolation_mode`) | source |
| Cache usage key mapping | `prompt_tokens_details.cached_tokens` / `cache_read_input_tokens` / `prompt_cache_hit_tokens` / `cached_tokens` → canonical `cache_read_tokens` (`agent/usage_pricing.py:683-697`) | source |

Authoritative authoring guide: `apps/docs/content/en/developer-guide/context-engine-plugin.md`.
Developer policy: `plugins/AGENTS.md` ("Plugins never touch core").

> **Bootstrap pitfall (verified the hard way).** A process that sets `HERMES_HOME` to a *different*
> data root and imports Hermes triggers the launch sync (`hermes_cli/venv_sync.py`
> `_prepare_borrowed_launch` → `_sync_source_dependencies(..., borrowed_from=owner)`): it provisions a
> per-root runtime and **re-launches the process into another interpreter**. `scripts/verify_hermes_load.py`
> avoids this with `HERMES_DISABLE_LAZY_INSTALLS=1` + `sys._hermes_relaunched = True`.

## 1. Context engine plugin — the contract we implement

### 1.1 ABC — `agent/context_engine/contract.py` (exported by `agent/context_engine/__init__.py`)

```python
class ContextEngine(ABC):
    # state the host reads directly off the engine
    last_prompt_tokens: int = 0; last_completion_tokens: int = 0; last_total_tokens: int = 0
    threshold_tokens: int = 0; context_length: int = 0; compression_count: int = 0
    threshold_percent: float = 0.75; protect_first_n: int = 3; protect_last_n: int = 6
    emit_automatic_compaction_status: bool = True

    @property @abstractmethod
    def name(self) -> str: ...                                   # L178-181
    @abstractmethod
    def update_from_response(self, usage: dict[str, Any]) -> None   # L202-209
    @abstractmethod
    def should_compress(self, prompt_tokens: int | None = None) -> bool  # L211-213
    @abstractmethod
    def compress(self, messages: list[dict[str, Any]], current_tokens: Optional[int] = None,
                 focus_topic: Optional[str] = None, force: bool = False,
                 memory_context: str = "") -> list[dict[str, Any]]      # L224-235
```

Concrete (overridable) members — all no-op/cheap by default:

| Member | Signature | Host semantics |
|---|---|---|
| `should_compress_info` | `(prompt_tokens=None) -> tuple[bool, str\|None]` | block reasons (L215) |
| `prune_tool_results_only` | `(messages, current_tokens=None, *, cold_cache=False, turn_start=None) -> (messages, n)` | deterministic trim, low cost trigger (L237) |
| `select_context` | `(request_messages, *, conversation_messages=None, incoming_message=None, budget_tokens=0) -> list\|None` | **per provider request (also retries)**, request-only, runs before cache-control; `None` keeps the request byte-identical (L252-272) |
| `on_turn_complete` | `(messages, usage=None, **kwargs)` | post-turn observation, fail-open, **skipped unless overridden** (L274) |
| `should_compress_preflight` | `(messages) -> bool` | cheap pre-API estimate (L287) |
| `should_defer_preflight_to_real_usage` | `(rough_tokens) -> bool` | L291 |
| `get_automatic_compaction_status_message` | `(*, phase, default_message, **context) -> str\|None` | L296 |
| `has_content_to_compress` | `(messages) -> bool` | gateway `/compress` guard (L307) |
| `bind_host` | `(host: EngineHost) -> None` | called once per agent after construction, before `on_session_start`; **only if overridden** (L312) |
| `on_turn_snapshot` | `(turn: TurnSnapshot) -> None` | finalized turn, frozen rows; **only if overridden** (L320) |
| `on_compaction_started` / `on_compaction_ended` | `(event: CompactionStarted)` / `(event: CompactionEnded)` | one `ended` per `started` (match `attempt_id`); **only if either is overridden** (L323-328) |
| `on_session_start` | `(session_id, **kwargs) -> None` | kwargs: `hermes_home, platform, model, context_length, conversation_id`; may include `boundary_reason, old_session_id, parent_session_id` (L330) |
| `on_session_end` | `(session_id, messages) -> None` | real boundaries only: CLI exit, `/reset`, gateway expiry (L333) |
| `on_session_reset` | `() -> None` | `/new`, `/reset`; default resets token counters (L336) |
| `get_tool_schemas` / `handle_tool_call` | `() -> list[dict]` / `(name, args, **kwargs) -> str` | engine tools (L353-360) |
| `get_status` | `() -> dict` | `last_prompt_tokens, threshold_tokens, context_length, usage_percent, compression_count` (L362) |
| `clone_for_agent` | `() -> ContextEngine` | default `copy.deepcopy(self)`; **override for locks/DB connections** (L375) |
| `update_model` | `(model, context_length, base_url="", api_key="", provider="", api_mode="") -> None` | sets `context_length`, resolves `threshold_tokens` (L382) |

Supporting dataclasses (same file): `ContextOwner(session_id, parent_session_id, role: OwnerRole, delegate_depth)` (L72),
`TurnSnapshot(messages: tuple[MessageView], usage: MessageView|None, turn_id=None, task_id=None, api_call_count=0, interrupted=False, failed=False, turn_exit_reason=None)` (L105),
`CompactionStarted(attempt_id, owner, trigger, messages, approx_tokens, focus_topic)` (L117),
`CompactionEnded(started, committed, session_id)` (L129), `EngineHost(owner(), stock_compressor())` (L155).
Snapshots are frozen: lists → tuples, dicts → `MappingProxyType`, opaque objects → `None` (`_freeze`, L86).

### 1.2 Discovery and loading — `plugins/context_engine/__init__.py` + `plugins/plugin_loader.py`

| Rule | Where |
|---|---|
| User engine directory: `$HERMES_HOME/plugins/<name>/`; bundled `plugins/context_engine/<name>/` wins on name collision | `_iter_engine_dirs`, L52-60 |
| Directory heuristic: `__init__.py` (first 8192 chars) contains `register_context_engine` **or** `ContextEngine` | `_is_context_engine_dir`, L42-49 |
| Name must match `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | `plugin_loader._PLUGIN_NAME_RE`, L114 |
| Activation: `context.engine: <name>` in `config.yaml`; `""`, `"default"`, `"compressor"` mean built-in; **no `plugins.enabled` entry needed**; `plugins.disabled` refuses it | `normalize_engine_name` L29, `is_turned_off` L87, `refused_as_disabled` L229 |
| `load_context_engine(name)` → instance or `None` (never raises) | L95-106 |
| Instance extraction: module `register(ctx)` → `ctx.register_context_engine(engine)`; **fallback**: any module-level `ContextEngine` subclass, instantiated with no args | `instance_from_module`, `plugin_loader.py:385-401` |
| Module loads under a synthetic namespace `_hermes_user_context_engine.p<sha16(resolved dir)>`; parent shells registered first; sibling `*.py` files are pre-executed as `<module>.<stem>`; `__path__ = [plugin_dir]` so nested subpackages import normally | `user_namespace` L87, `_load_plugin_module_locked` L325-363 |
| `plugins.isolation: in_process` (default) imports into the Hermes process; `host` → `user_plugin_host().load_instance(...)` remote proxy | `_load_engine_from_dir` L109-126, `plugin_isolation.user_plugin_host` L301 |
| Engine may register slash commands via `ctx.register_command(name, handler, description, args_hint)` | `_EngineCollector.register_command` L140 |
| `plugin.yaml` is optional; only `description` is read by this loader | `read_plugin_description`, L146 |

### 1.3 Lifecycle — exact call order (what the host does to the engine)

```
agent/agent_init.py
  _select_context_engine           L1700-1740  load_context_engine(name)  [dir path, fresh instance per load]
                                               or get_plugin_context_engine().clone_for_agent()  [general-plugin path]
  model_thresholds assigned        L1775-1776  (only if compression.model_thresholds configured)
  engine.update_model(...)         L1777-1779
  bind_engine_host(agent, build)   L1788-1794  → engine.bind_host(EngineHost(owner, build))   (if overridden)
  bind_session_state(...)          L1796       (if engine exposes it — including via attribute forwarding)
  on_session_start(session_id, hermes_home=..., platform=..., model=..., context_length=..., conversation_id=...)   L1939-1944

per provider request   agent/turn_request_assembly.py:131  _apply_context_engine_selection → select_context(...)   (if overridden)
per API response       agent/turn_usage.py:153-259          record_response_usage → update_from_response(usage_dict)
per turn               agent/turn_context_compaction.py     should_compress_preflight / should_compress_info / should_compress
                       agent/context_engine/host.py:192-210 start_engine_attempt → on_compaction_started → compress
                       host.py:177-178, 221-227             attempt.finish → on_compaction_ended
turn end               agent/conversation_loop.py:1420-1435 observe_turn → on_turn_snapshot(TurnSnapshot)  (if overridden)
                                                                then on_turn_complete(...)                 (if overridden)
/new, /reset           on_session_reset()
CLI exit / gateway     run_agent.py:189  on_session_end(session_id, messages)
```

### 1.4 `usage_dict` — the only usage shape the engine receives (`agent/turn_usage.py:199-208`)

```python
{
  "prompt_tokens": int, "completion_tokens": int, "total_tokens": int,     # always present (legacy keys)
  "input_tokens": int, "output_tokens": int,                                # canonical buckets (optional on old hosts)
  "cache_read_tokens": int, "cache_write_tokens": int, "reasoning_tokens": int,
}
```

Canonical split: `prompt_tokens == input_tokens + cache_read_tokens + cache_write_tokens`. A response
without usage calls `update_from_response({})` (L166-171). **Cache hit ratio = `cache_read_tokens / prompt_tokens`.**

### 1.5 What the host reads from / writes to `agent.context_compressor`

Reads: `last_prompt_tokens`, `threshold_tokens`, `context_length`, `compression_count`,
`protect_first_n`/`protect_last_n` (`turn_context_compaction.py:307`), and via `getattr(..., default)`:
`awaiting_real_usage_after_compression`, `note_usage_less_response`, `_verify_compaction_cleared_threshold`,
`_context_probed`, `_context_probe_persistable` (`turn_usage.py:167-172, 212, 252-259`).
Writes: `_context_probed = False`, `_context_probe_persistable = False` (`turn_usage.py:259-260`),
`threshold_percent = ...` (`conversation_compression.py:1885`), `model_thresholds = ...` (`agent_init.py:1776`),
`_flush_scan_cursor_invalidated = False` (`turn_finalizer.py:346`).
Identity checks skip un-overridden hooks: `type(engine).<hook> is ContextEngine.<hook>` for
`select_context`, `on_turn_complete`, `on_turn_snapshot`, `on_compaction_*`, `bind_host`
(`conversation_loop.py:1355`, `host.py:129, 161, 197-200`).
Thread model: `compress()` and boundary callbacks may run on pooled daemon threads; instances shared
across sessions must be thread-safe (authoring guide, "Thread safety").

### 1.6 How Cache-Aware-Context Phase 1 maps onto this contract

| Host call | Engine response (`src/cache_aware_context/plugin/engine.py`) | Telemetry |
|---|---|---|
| `update_model` | `super().update_model` then `stock.update_model(**same)`; state pulled from stock | — |
| `bind_host(host)` | `stock = host.stock_compressor()`; `_pull_stock_state()` | — |
| `on_session_start(sid, **kw)` | forward to stock; pull state | `sessions` upsert (home, platform, model, context_length, conversation_id, boundary_reason) |
| `select_context(req, ...)` | timestamp; **return `None`** (request untouched) | per-request start, `request_messages` |
| `update_from_response(usage)` | `store.record_api_call`; `stock.update_from_response`; pull state | `api_calls` row (all buckets, `cache_hit_ratio`, `latency_ms`, `usage_available`) |
| `should_compress*`, `prune_tool_results_only`, `has_content_to_compress`, `compress`, status message | delegate to stock verbatim, pull state | — (behaviour == built-in) |
| `on_compaction_started/ended` | — | `compactions` row (attempt_id, trigger, approx_tokens, committed) |
| `on_turn_snapshot(turn)` | — | `turns` row + `loop_warnings`; hashes = `sha256(name + canonical_json(args))[:16]` per tool call; stamps the turn's `api_calls` |
| `on_session_reset` / `on_session_end` | forward to stock | `ended_at`, `message_count` |
| `clone_for_agent` | fresh engine sharing the DB path (connections are not copyable) | — |
| attribute read/write of unknown names | forward to the stock (reads always; writes when the stock owns the attribute; `threshold_percent`/`protect_*` mirrored) | keeps host code touching `ContextCompressor`-private state working |

Fail-open: every telemetry write is wrapped; a store error is logged at debug and never reaches the loop.

## 2. General plugin system (reference; not used by Phase 1)

- Manifest `plugin.yaml` → `PluginManifest` (`hermes_cli/plugins_manifest.py:363`): `name, version, description,
  author, requires_env, optional_env, provides_tools, provides_hooks, kind, requires_hermes, capabilities,
  manifest_version, api_version, requires_plugins, …`. `kind ∈ {standalone (default, opt-in via
  plugins.enabled), backend, exclusive, platform, model-provider}` (L28). `_detect_kind_from_source` (L288-299)
  coerces memory/cron/computer-use/secret-store markers to `exclusive` — **context engines are not in its marker
  list**, so declare `kind: exclusive` explicitly (own discovery via `context.engine`; the general scanner then
  lists it as not enabled and does not import it — verified, §9).
- `ctx.register_hook(hook_name, callback, *, hold_stream=False)` (`hermes_cli/plugins_context.py:862`);
  `VALID_HOOKS` (`hermes_cli/plugins.py:114-160`): `pre_tool_call, on_tool_start, post_tool_call,
  transform_terminal_output, transform_tool_result, transform_llm_output, pre_llm_call, post_llm_call,
  on_stream_*, pre_verify, pre_api_request, post_api_request, api_request_error, pre/post_auxiliary_call,
  transform_api_error_classification, on_session_start/end/finalize/reset/delete/open, …`.
- `post_tool_call` kwargs (`tools/calls.py:133-137`): `tool_name, args, result, task_id, session_id, tool_call_id,
  turn_id, api_request_id, conversation_id, duration_ms, status, error_type, error_message, middleware_trace`.
- `post_llm_call` kwargs (`agent/turn_finalizer.py:534-545`): `session_id, task_id, turn_id, user_message,
  assistant_response, conversation_history, model, platform, side_question_token, review_signals` — **no usage**,
  which is why token telemetry must live in a context engine.
- `ctx.register_tool(name, toolset, schema, handler, check_fn=None, requires_env=None, is_async=False, ...)`.

## 3. Memory provider plugin — contract implemented by Phase 2 (`cache-aware-memory`)

ABC `agent/memory_provider.py:127 MemoryProvider`: abstract `name` (L152), `is_available()` (L159),
`initialize(session_id, **kwargs)` (L163), `get_tool_schemas()` (L218). Key hooks:
`prefetch(query, *, session_id="") -> str` (L197), `queue_prefetch` (L202), `sync_turn(user_content,
assistant_content, *, session_id="", messages=None, turn_author=None)` (L210), `handle_tool_call` (L222),
`shutdown` (L226), `on_turn_start` (L231), `on_session_end(messages)` (L250), `on_session_switch` (L253),
`on_pre_compress(messages) -> str` (L261), `on_delegation` (L265), `on_memory_write` (L279), `get_config_schema`
(L268). One external provider at a time, selected by `memory.provider` (sentinels `""/default/builtin/built-in/none`
= core store, L37).

Loader — `plugins/memory/__init__.py` (verified through the real loader, see §9):

| Rule | Where |
|---|---|
| Directory heuristic: `__init__.py` (first 8 KB) mentions `register_memory_provider` or `MemoryProvider`, with an AST fallback | `_is_memory_provider_dir` L67, `_defines_memory_provider` L81 |
| Resolution: bundled → `$HERMES_HOME/plugins/<name>/` → project dir → entry point | `find_provider_dir` L149 |
| Listing for pickers: `(name, description, available)` | `discover_memory_providers` L200 |
| `load_memory_provider(name, *, register_skills=None, manager=None)` → instance or `None`; refuses `plugins.disabled` | L222-254 |
| Load: `register(ctx)` via `_ProviderCollector.collect` → `ctx.register_memory_provider(provider)`; else a module-level `MemoryProvider` subclass. User providers load under the synthetic namespace `_hermes_user_memory.<name>__source_<sha16>` (observed) | `_load_provider_from_dir` L378, `_ProviderCollector` L446, `register_memory_provider` L506 |

Host behaviour the provider must respect:

- `initialize` kwargs (`agent/agent_init_memory_provider.py:96-150`): `session_id`, `platform`,
  `hermes_home=str(get_hermes_home())`, `agent_context` (`"primary"` | `"cron"` | `"subagent"` | `"flush"` —
  non-primary contexts skip writes), optional `parent_session_id`, `warning_callback`/`status_callback` (CLI),
  `notice_callback`, `resumed`, `message_count`, `session_title`.
- Tool registration (`agent/memory_manager.py:303-345`): a provider tool whose name is in `_HERMES_CORE_TOOLS`
  is ignored with a warning ("rename the provider's tool to something unique"); a duplicate provider tool name is
  ignored. Hence `cache_memory_search` / `cache_memory_add`.
- Invocation sites: `prefetch` (L382 synchronous, L390 background), `sync_turn` (L493, secret-scrubbed content),
  `handle_tool_call(name, args, **kwargs)` (L630), `on_session_end(redacted)` (L662), `on_pre_compress(messages, **kwargs)`
  (L760), `shutdown` (L912), `bind_store` (L993). `recall_status()` feeds the recall indicator (L434).

Policy: new providers ship as standalone repos (`plugins/AGENTS.md`); background work must go through
`agent.memory_provider.spawn_context_thread` inside Hermes.

## 4. Session storage schema (read-only knowledge for later phases)

`persistence/sqlite/_schema_ddl.py` (`SCHEMA_VERSION = 35`, L127), DB file `$HERMES_HOME/state.db`:

- `sessions(id PK, source, created_source, user_id, session_key, chat_id, …, model, model_config, system_prompt_hash,
  parent_session_id, started_at, ended_at, end_reason, message_count, tool_call_count, input_tokens, output_tokens,
  cache_read_tokens, cache_write_tokens, reasoning_tokens, api_call_count, tool_names, prompt_cache_clock, …)` (L192-262)
- `messages(id PK, session_id FK, role, content, tool_call_id, tool_calls, tool_name, timestamp, token_count,
  reasoning, reasoning_content, message_uid, absorbed_message_uids, tool_call_uids, tool_call_uid, active, compacted, …)` (L264-295)
- `session_model_usage(session_id, model, billing_*, task, api_call_count, input_tokens, output_tokens,
  cache_read_tokens, cache_write_tokens, reasoning_tokens, …)` (L304-324)
- FTS5 `messages_fts` / `messages_fts_trigram` (L814, L934).

Our Phase 1 telemetry never touches `state.db`; it keeps its own DB under `%LOCALAPPDATA%\cache-aware-context\`.

## 5. Compatibility rules to respect (plugins/AGENTS.md)

- Never modify Hermes core; use the ABC/`ctx` surface. Internal import paths are not API (moved modules raise `ImportError`).
- `compression.model_thresholds` is the only `compression.*` key that is part of the engine contract (host assigns `engine.model_thresholds` before `update_model`).
- A real `select_context()` replacement changes the cache prefix on the turns it changes the selection — return stable selections; Phase 1 returns `None`.
- Tools/skills changes apply on `/reset`; config changes on restart. `security.redact_secrets` is snapshotted at import time.

## 6. Open items / not verified

- Behaviour under `plugins.isolation: host` (remote proxy engine/provider) — untested; the user's home runs `in_process`.
- Exact `cache_read_tokens` values reported by z.ai for GLM-5.4 (`chat_completions`): the normalizer accepts
  `prompt_tokens_details.cached_tokens`; whether the provider populates it is what the Phase 1 baseline will show.
  **No live baseline yet** — see `docs/PHASE1_BASELINE_NOTES.md` (the live session predated the config change;
  a gateway restart + new session is required).
- `on_turn_complete` coverage is best-effort by contract (abnormal exits skip it); Phase 1 relies on
  `on_turn_snapshot`, which fires from the same finalization seam.

## 7. Bootstrap facts that bit (verified)

- In-process plugins run in the per-data-root isolated runtime (`installs/<id>/environments/<hash>/venv`,
  Python 3.14.9, numpy 2.5.5), not in `hermes-agent/venv` (3.11, stale dist metadata).
- A process that sets `HERMES_HOME` to a different data root and imports Hermes is re-launched into a freshly
  provisioned interpreter (`hermes_cli/venv_sync.py` `_prepare_borrowed_launch`). Scripts must set
  `HERMES_DISABLE_LAZY_INSTALLS=1` and `sys._hermes_relaunched = True` before importing Hermes.
- The gateway's cached-agent signature excludes `context.engine`; config changes need `/restart` + a new session.
- `plugin.yaml` `kind: exclusive` keeps the general plugin scanner from importing a context engine / memory
  provider as a standalone plugin (the source-marker coercion does not recognise context engines).

## 8. How Cache-Aware-Context maps onto this contract

### 8.1 Memory provider (`plugin/memory_provider.py`)

| Host call | Provider response | Effect |
|---|---|---|
| `initialize(session_id, **kw)` | read `hermes_home`, `platform`, `agent_context`; `writes = context == "primary"`; open `HybridEngine` at `%LOCALAPPDATA%\cache-aware-context\memory.db` (`CACHE_AWARE_MEMORY_DB`), embedder from env or hashed fallback | index loaded (chunks + BM25 + int8 vectors) |
| `sync_turn(user, assistant)` | chunk the turn, dedupe by hash, `add_chunks(source="turn")` | recallable after compaction |
| `on_pre_compress(messages)` | index user/assistant rows about to be compacted (`source="compressed"`) | nothing lost to the summary |
| `prefetch(query)` | trivial prompts → ""; else hybrid top-3 → `<memory provider="cache-aware-memory">` block (≤1500 chars); `recall_status()` | context injected next turn |
| `handle_tool_call("cache_memory_search"/"cache_memory_add")` | JSON string; never raises | agent-callable recall / notes |
| `on_session_end` / `shutdown` | `engine.save()`; `shutdown` closes | persisted (WAL SQLite) |

### 8.2 Unified context engine (`plugin/cache_aware_engine.py`, Phase 3)

Host facts the packer is built around (verified in `agent/conversation_loop.py:1372-1412`):

- `select_context(api_messages, conversation_messages=<structural clones or None>, incoming_message=<clone>,
  budget_tokens=engine.context_length)` — `budget_tokens` is the **model window**, so the packer derives its
  own budget (`threshold_percent × window − reserve`) and acts only when the assembled request exceeds it.
- The request list is a copy stripped of persistence fields; **history is never mutated** and the engine's
  output is **not persisted** — the full history arrives again next turn. Hence the remembered layout
  (repack hysteresis): stubs are re-applied to the same block ids until the next repack.
- Return contract: `None` = request untouched; otherwise a **non-empty list of dicts** (the host strips
  persistence fields again). Message count and roles are never changed by this engine — only contents are
  stubbed in place — so the request stays structurally valid for every OpenAI-compatible provider.
- `discover_context_engines()` marks a user engine `available` only when it is the configured one (a user
  engine's code runs only when turned on); other installed engines are listed from their manifest as not
  available — expected, not a defect.
- Steering / memory blocks are inserted as `system` rows immediately before the trailing user message, and
  only when the request ends with a user turn (a system row between tool results may be rejected by some
  providers); otherwise the decision is logged and re-evaluated next turn.
- The loop guardrail uses the same `tool_call_hash` / `analyze_sequence` as the telemetry (`loopguard.py`).

## 9. Verification record

`scripts/verify_hermes_load.py` deploys all three plugins into a temp `HERMES_HOME` and drives them through the
real loaders: **89/89 checks** on the Hermes runtime (Python 3.14.9, numpy 2.5.5) and on the dev venv (3.11.15)
— both context engines through the host lifecycle (`bind_engine_host` / `observe_turn` /
`start_engine_attempt`), the unified engine's `select_context` packing (Zone A same objects, dead-end stubs,
guardrail steering, `context_packs` / `guardrail_interventions` rows, second pass `None`), the memory provider
(`load_memory_provider`, concurrent writes, persistence), `hermes plugins validate` → "Validation passed" for
the three directories, and the general scanner listing all three as `exclusive` / not enabled.
