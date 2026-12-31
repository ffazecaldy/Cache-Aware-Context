# Phase 1 baseline notes — live telemetry on GLM-5.4

Generic, anonymized engineering findings. No session IDs, PIDs, paths or timestamps from any machine
belong in this file (see `AGENTS.md` → public-repo security rule).

## Finding 1 — no live telemetry in a session that predates the config change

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

### Attempt 3 — live telemetry recorded by the engine (pass-through `cache-aware-telemetry`)

Sessions created after the restart are recorded by the engine itself: over the first recorded multi-turn
sessions the aggregate (anonymised) was **≈98.6 % cache hit** (3.07 M cached of 3.11 M prompt tokens, 9 API
calls, 220 tool calls, `cache_write_tokens = 0`, zero uncached waste beyond the first prompt, tool repetition
0.9 %, no loop warnings). z.ai populates `prompt_tokens_details.cached_tokens` for GLM-5.4 and Phase 1's
`cache_hit_ratio` is exact. Switching `context.engine` to `cache-aware-context` adds the `pack_events` /
`retrieval_events` rows the live HUD displays.

### Attempt 2 (after a Desktop-app restart, post-fix)

- The engine **loaded in the real gateway process**: a new desktop session created after the restart wrote its
  `sessions` row at creation time (`on_session_start` → `upsert_session`, platform `desktop`, model `glm-5.4`,
  engine version recorded) — the loader, the ABC subclass and the telemetry store all work live. No API call was
  made in that session yet, so `api_calls = 0` there.
- The restart was of the Desktop app only; the gateway process kept running, so the long-running chat that
  started *before* the config change kept its warm agent (built-in compressor) — its turns are not in the
  telemetry DB. A `hermes gateway restart` (or simply using the new session) is what produces `api_calls` rows.
- **Does GLM-5.4 on z.ai populate cached-token counts?** Yes. Hermes's own session accounting for that live
  multi-turn chat (115 API calls, 104 tool calls — same `usage_dict` normaliser the engine receives) shows,
  as an anonymised aggregate: `cache_read_tokens / (input + cache_read + cache_write) ≈ 97 %`,
  `cache_write_tokens = 0`. So `prompt_tokens_details.cached_tokens` is populated and Phase 1's
  `cache_hit_ratio` will be exact once the engine is attached to a session.

### Attempt 1 (first try) — no live telemetry: the engine never loaded in the live session
