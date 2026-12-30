# Phase 1 baseline notes — live telemetry on GLM-5.4

## Session of 2026-12-30 — no live telemetry captured; root cause identified (the engine never loaded in the live session)

### Timeline (verified, read-only)

| Time | Event | Source |
|---|---|---|
| 17:33:32 | gateway **pid 9716** started: `python -m hermes_cli.main --profile default gateway run --quiet`, `HERMES_HOME=C:\Users\Admin\AppData\Local\hermes` | `gateway.pid`, `Win32_Process` |
| 18:07:26 | this chat's session `local-ba0ae08d…` started — the agent, and therefore its **context engine**, was built here with `context.engine` unset → built-in compressor | `state.db` `sessions.started_at` |
| 18:51:59 | `context.engine: cache-aware-telemetry` written to `config.yaml` | file mtime; `config.yaml:225-226` |
| 18:53 | the user's next message arrived **in the same session** (no `/reset`) → same warm agent → still the built-in compressor | session id unchanged |
| 18:54 | `%LOCALAPPDATA%\cache-aware-context\telemetry.db`: schema present, **0 rows in every table** | read-only `sqlite3` |

(The empty DB file itself had been created at 18:29 by an earlier unit test that touched the default
path through `clone_for_agent()`; tests now always use temp paths and the clone shares the engine's DB.)

### Why the engine could not activate mid-session (hermes-agent source, read-only)

1. The engine is chosen **once per agent build**: `_build_context_engine` → `_select_context_engine` →
   `configured_engine(cfg)` → `load_context_engine(name)` (`agent/agent_init.py:1700-1794`). Nothing re-evaluates
   it while the agent lives — by design ("Never break prompt caching — don't change context, tools or system
   prompt mid-conversation").
2. The gateway **caches built agents**; its cache key `gateway/run_agent_cache.py::_agent_config_signature`
   covers model, API-key hash, base_url, provider, api_mode, capabilities, toolsets, ephemeral prompt, cache
   keys and user ids — **`context.engine` is not part of it**, so changing the engine never busts a warm agent.
3. `load_config_readonly()` serves the in-process cached view (`ConfigStore.active().read(MERGED, readonly=True)`),
   so a long-running gateway does not see an external `hermes config set` until it restarts — the documented
   rule: "Config changes: In gateway: `/restart`. In CLI: exit and relaunch."

No `Context engine … falling back` / `Using context engine` line appears in `logs/agent.log` for the
session: the engine was never attempted, i.e. the loader itself is not at fault (it loads cleanly through
the real loader on Python 3.14.9 — `scripts/verify_hermes_load.py`, 55/55).

### Required to start the baseline (not done from inside the session — restarting the gateway kills this chat's backend)

```bash
hermes gateway restart            # Desktop app: restart the app instead
# start a NEW chat (new session -> new agent build -> cache-aware-telemetry loaded), use GLM-5.4 for a few multi-turn tasks
cache-aware-context report
```

### What to check once rows exist

- `api_calls.cached_tokens` (Hermes `cache_read_tokens`) > 0 on every call after the first → z.ai populates
  `prompt_tokens_details.cached_tokens` (the normaliser's first alias for OpenAI-compatible
  `chat_completions`, `agent/usage_pricing.py:683-697`; other accepted spellings: `cache_read_input_tokens`,
  `prompt_cache_hit_tokens`, `cached_tokens`). The canonical split is
  `prompt_tokens = input_tokens + cache_read_tokens + cache_write_tokens`, so `cache_hit_ratio` is exact.
- If `cached_tokens` stays 0 across multi-turn context: z.ai omits the field on this endpoint. Record it here;
  the hit rate is then unmeasurable from usage and Phase 3 needs a proxy (identical-prefix token estimate from
  `request_messages` vs. the first call's prompt).
- `latency_ms` = request assembly + provider call (`select_context → update_from_response`); per-session
  p50/p95 in `report`.
- `turns.tool_hashes` / `loop_warning` for the session's tool loops.

### End-of-session re-check (Phase 2 mission, Step 3.4)

Re-ran `cache-aware-context report` at the end of the Phase 2 session: still **0 rows** — expected, same
session and same warm gateway agent as above. No GLM-5.4 cache figures can be reported yet.
