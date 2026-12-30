# Phase 1 baseline notes — live telemetry on GLM-5.4

Generic, anonymized engineering findings. No session IDs, PIDs, paths or timestamps from any machine
belong in this file (see `AGENTS.md` → public-repo security rule).

## Finding 1 (first attempt) — no live telemetry: the engine never loaded in the live session

**Symptom.** `context.engine: cache-aware-telemetry` was set while a chat session was already running;
after several tool calls the telemetry DB had schema but **0 rows in every table**, and the agent log showed
no `Context engine …` line at all (the engine was never attempted — the loader itself was not at fault).

**Mechanism (hermes-agent source, read-only).**

1. The context engine is chosen **once per agent build**: `_build_context_engine` → `_select_context_engine`
   → `configured_engine(cfg)` → `load_context_engine(name)` (`agent/agent_init.py:1700-1794`). Nothing
   re-evaluates it while the agent lives — by design ("Never break prompt caching — don't change context,
   tools or system prompt mid-conversation"). A session started before the config change keeps the
   built-in compressor even across subsequent turns in the same session.
2. The gateway **caches built agents**; its cache key `gateway/run_agent_cache.py::_agent_config_signature`
   covers model, API-key hash, base_url, provider, api_mode, capabilities, toolsets, ephemeral prompt,
   cache keys and user ids — **`context.engine` is not part of it**, so changing the engine never busts
   a warm agent. (The same applies to `memory.provider` for memory providers.)
3. `load_config_readonly()` serves the in-process cached view (`ConfigStore.active().read(MERGED, readonly=True)`),
   so a long-running gateway does not see an external `hermes config set` until it restarts — the documented
   rule: "Config changes: In gateway: `/restart`. In CLI: exit and relaunch."

**Procedure that makes the baseline start** (restart cannot be done from inside the session — it kills
the chat's own backend):

```bash
hermes config set context.engine cache-aware-telemetry
hermes gateway restart            # Desktop app: restart the app instead
# start a NEW chat (new session -> new agent build -> engine loaded), use GLM-5.4 for a few multi-turn tasks
cache-aware-context report
```

## What to check once rows exist

- `api_calls.cached_tokens` (Hermes `cache_read_tokens`) > 0 on every call after the first → z.ai populates
  `prompt_tokens_details.cached_tokens` (the normaliser's first alias for OpenAI-compatible
  `chat_completions`, `agent/usage_pricing.py:683-697`; other accepted spellings: `cache_read_input_tokens`,
  `prompt_cache_hit_tokens`, `cached_tokens`). Canonical split:
  `prompt_tokens = input_tokens + cache_read_tokens + cache_write_tokens`, so `cache_hit_ratio` is exact.
- If `cached_tokens` stays 0 across multi-turn context: z.ai omits the field on this endpoint — the hit
  rate is then unmeasurable from usage and Phase 3 needs a proxy (identical-prefix token estimate from
  the first call's prompt vs. the current request).
- `latency_ms` = request assembly + provider call (`select_context → update_from_response`); per-session
  p50/p95 in `report`.
- `turns.tool_hashes` / `loop_warning` for the session's tool loops.

## Live results

See the "Live run" section below once a post-restart session has been recorded.
