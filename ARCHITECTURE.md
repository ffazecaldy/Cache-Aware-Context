# Architecture — Cache-Aware Context

A native, cache-aware **Context Engine** (and later **Hybrid Memory Provider**) plugin for Hermes
Agent, engineered for long-context reasoning models (GLM-5.4 first). Goals: prompt-cache hit rate
> 90 %, no repetitive tool-call / marathon-thinking loops, from-scratch hybrid retrieval.
Zero-framework core: Python 3.11+ stdlib, `numpy`, `sqlite3`. No LangChain / LlamaIndex / Mem0 /
Chroma / Qdrant or any agent wrapper.

The Hermes contract every phase builds on is verified, not assumed: see
[`docs/HERMES_PLUGIN_CONTRACT.md`](docs/HERMES_PLUGIN_CONTRACT.md).

## Principles

1. **Measure before changing.** Phase 1 is a strict pass-through: request bytes are never altered.
2. **Never break the cache prefix without a reason.** The only hook that can replace a request is
   `select_context()`; it must return `None` (or a byte-equal list) whenever its decision did not change.
3. **Telemetry is fail-open.** A store error is logged and swallowed; it never reaches the agent loop.
4. **Deterministic and offline-testable.** Hashes, packing and fusion are pure functions with unit tests;
   the only integration point (the Hermes loader) is exercised by a dedicated script.

## Phase 1 — telemetry pass-through (done)

```
Hermes host (agent_init / turn_request_assembly / turn_usage / conversation_loop / context_engine.host)
   │  update_model → bind_host → on_session_start → select_context* → update_from_response*
   │  → should_compress* / compress / on_compaction_* → on_turn_snapshot → on_session_end
   ▼
CacheAwareTelemetryEngine  (src/cache_aware_context/plugin/engine.py)  — subclass of agent.context_engine.ContextEngine
   ├── delegates every compaction verb to the agent's stock compressor (host.stock_compressor())
   ├── copies the stock's public token/threshold state after each call (what the host reads)
   ├── forwards unknown attribute reads/writes to the stock (ContextCompressor-private state keeps working)
   └── writes telemetry (fail-open)
         ▼
TelemetryStore  (telemetry/store.py)  SQLite, WAL, one connection per engine, RLock, multi-process safe
   tables: sessions · api_calls · turns · compactions · loop_warnings · meta
   location: %LOCALAPPDATA%\cache-aware-context\telemetry.db   (CACHE_AWARE_CONTEXT_DB overrides; never inside a cloud-synced folder)
         ▼
analyzer.py  (pure functions)  →  cli.py `report` (table / --json)
```

### What each hook records

| Hook | Row | Fields |
|---|---|---|
| `on_session_start` | `sessions` upsert | `hermes_home, session_id, conversation_id, parent_session_id, boundary_reason, model, provider, platform, context_length, engine_version, started_at` |
| `select_context` | (memory) | request start timestamp, `request_messages`; returns `None` |
| `update_from_response(usage_dict)` | `api_calls` | `prompt_tokens, cached_tokens (=cache_read_tokens), input_tokens, completion_tokens, cache_write_tokens, reasoning_tokens, total_tokens, cache_hit_ratio, latency_ms, usage_available, request_messages, seq` |
| `on_turn_snapshot(TurnSnapshot)` | `turns` + `loop_warnings` | usage of the turn's last call, `api_call_count, message_count, interrupted, failed, turn_exit_reason`, `tool_call_count, tool_hashes, sequence_hash, repeated_calls, max_consecutive_run, sequence_repeated, loop_warning`; stamps the turn's `api_calls` |
| `on_compaction_started/ended` | `compactions` | `attempt_id, trigger, approx_tokens, focus_topic, message_count, committed` |
| `on_session_end` | `sessions` update | `ended_at, message_count` |

### Metric definitions (`telemetry/analyzer.py`)

| Metric | Definition |
|---|---|
| `cache_hit_ratio` | Σ`cached_tokens` / Σ`prompt_tokens` (weighted by sums, never a mean of ratios) |
| `input_tokens` (uncached) | Σ`input_tokens` — the canonical bucket Hermes computes as prompt − cache reads/writes |
| `uncached_waste_tokens` | Σ`input_tokens` − first call's `prompt_tokens` (the first prompt can never be a cache read): "should have been cached" baseline |
| `p50/p95_latency_ms` | linear-interpolated percentiles of per-call `latency_ms` = `select_context → update_from_response` wall time (request assembly + provider call) |
| `tool_repetition_rate` | Σ`repeated_calls` / Σ`tool_calls` over turns |

### Loop signals (`telemetry/loopguard.py`, deterministic)

- Tool-call identity: `sha256(name + "\n" + canonical_json(arguments))[:16]`; argument key order and
  string-vs-parsed JSON do not matter; runtime ids are ignored.
- `consecutive_run`: longest run of identical *adjacent* calls ≥ 3.
- `high_repetition`: with ≥ 4 calls, share of calls already seen earlier in the turn ≥ 0.5.
- `sequence_repeat`: a later turn (≥ 2 calls) repeats an earlier turn's exact ordered sequence hash (32 hex).
  Single-call turns are exempt (a lone `terminal ls` every turn is not a loop signal).

### Deployment shape

Hermes (default `plugins.isolation: in_process`) imports user engines **inside its own process**, so
`cache-aware-context deploy` writes a self-contained directory:

```
$HERMES_HOME/plugins/cache-aware-telemetry/
├── __init__.py            # register(ctx) → ctx.register_context_engine(CacheAwareTelemetryEngine())
├── plugin.yaml            # name, version, description, kind: exclusive
└── cache_aware_context/   # vendored copy of the package (stdlib-only)
```

Activation is a config change only: `context.engine: cache-aware-telemetry`. The general plugin scanner
lists it as `exclusive` / not enabled and never imports it as a standalone plugin (verified).

## Phase 2 — hybrid retrieval engine (done, `src/cache_aware_context/retrieval/`)

From scratch, no vector DB, no RAG framework:

```
HybridEngine (hybrid.py)  ── owns SQLite (WAL) ── chunks · bm25_docs · vectors · engine_meta
  ├── Chunker (chunker.py)        structure-aware: markdown by headings (breadcrumbs), code by def/class boundaries
  │                               (nested defs stay in the parent; methods of an oversized class become chunks),
  │                               line windows with overlap; path + line range + sha1 content hash (dedupe)
  ├── BM25Index (bm25.py)         exact BM25, k1=1.5 b=0.75; term -> {doc: tf} postings + per-doc term counts;
  │                               incremental add/update/delete; length normalisers rebuilt lazily; one compact
  │                               row per doc in SQLite (packed term/tf lists), index rebuilt on load
  ├── Int8VectorIndex (vector_index.py)  per-vector symmetric int8 quantisation (scale = max|v|/127), cosine via
  │                               int32 integer matmul (chunked, bounded temporaries) * scales / de-quantised norms;
  │                               deterministic top-k by lexsort (score desc, id asc); ~3.9x smaller than float32;
  │                               FloatVectorIndex = exact reference for recall
  ├── Embedder (embedder.py)      Protocol embed(texts) -> [n, dim] float32 L2-normalised;
  │                               HashedNgramEmbedder (crc32 feature hashing of uni+bi-grams, dim 384, cached)
  │                               and OpenAICompatibleEmbedder (stdlib urllib, any /v1/embeddings endpoint)
  └── fusion (hybrid.py)          RRF: score(d) = Σ w_r / (60 + rank_r(d)); optional exponential recency decay
```

Integration seams: `HybridEngine.index_path()` (CLI `index`), `HybridEngine.search()` (CLI `search`,
`--mode bm25|vector|hybrid`), and the Hermes `MemoryProvider` `cache-aware-memory`
(`plugin/memory_provider.py`): `sync_turn` / `on_pre_compress` index turns and compacted context,
`prefetch` injects a `<memory>` block, `cache_memory_search` / `cache_memory_add` are agent tools.
Index DB: `%LOCALAPPDATA%\cache-aware-context\memory.db` (outside any cloud-synced folder; shared by the CLI and the provider).

Benchmarks (`docs/BENCHMARKS_PHASE2.md`, Hermes runtime Python 3.14.9 / numpy 2.5.5, dim 384, 60 queries):

| chunks | build (BM25 + embed + quantize) | float32 → int8 | p50 BM25 / int8 / hybrid | Recall@10 int8 vs float32 |
|---:|---|---|---|---|
| 10,000 | 2.5 s + 4.8 s + 0.03 s | 15.4 → 3.9 MB (3.92×) | 5.7 / 5.5 / 11.1 ms | 0.985 |
| 50,000 | 12.8 s + 23.8 s + 0.16 s | 76.8 → 19.6 MB (3.92×) | 33.6 / 25.3 / 59.0 ms | 0.988 |

Pure-Python BM25 scoring and NumPy integer matmul are the hot spots; both are linear in corpus size and
acceptable for a zero-framework baseline that runs inside the Hermes process.

## Phase 3 — prefix-stable packer, session DAG pruning, loop guardrail (done, `src/cache_aware_context/packer/` + `plugin/cache_aware_engine.py`)

```
Hermes host  ── select_context(request_messages, budget_tokens=context_length)  every turn
      │
      ▼
CacheAwareContextEngine  (subclass of the Phase 1 telemetry engine: compaction still delegated to the stock compressor)
  ├── Zone A  PrefixLock  ─ leading `system` messages → Blocks (pinned) → SHA-256 fingerprint, locked once per session;
  │                        same objects returned every turn; re-locked only by a controlled reset (host changed the system
  │                        prompt / session reset / compaction commit bumps a generation counter)
  ├── Zone B  SessionDAG  ─ user → tool_call → tool_result nodes (signature = name::sha1(args), status ok/error, state hash)
  │      └ dead-end branch = ≥ min_run consecutive error results without a state change
  │        → collapsed into one deterministic Lesson-Learned node (attempted signatures, reason, count, original ids)
  │          the pruned tool outputs are replaced in place by stubs; the branch's last result carries the lesson text
  ├── LoopGuardrail ── Phase 1 hashes (tool_call_hash) over the last 16 calls: 3 identical in a row, or a 2-4 call cycle
  │        repeated → circuit-breaker steering `system` message inserted before the trailing user message
  │        (never when the request does not end with a user turn), logged to guardrail_interventions
  ├── 0/1 knapsack ── only when the assembled request exceeds threshold_percent × context_length − reserve:
  │        costs discretised UP to 32-token quanta (exact DP, classic items×capacity table; greedy above 2M cells),
  │        pinned = incoming message / images / assistant tool_call rows; utility = kind weight × recency
  │        repack hysteresis: pack the free blocks to 60 % of the room and REMEMBER the layout (the host hands the
  │        full history every turn), so following turns append untouched → pure-append requests stay cache hits
  │        dropped blocks are stubbed in place (message count and roles never change → structurally valid request)
  └── optional hybrid retrieval (Phase 2) → `<cache-aware-memory>` block before the trailing user message

  fail-safe: any exception / malformed input → None (byte-identical request) + warning; None whenever nothing changed
  telemetry: context_packs (fingerprint, prefix/dynamic tokens, budget, dropped, method, guardrail kind, latency)
```

Benchmark (`docs/BENCHMARKS_PHASE3.md`, 40 simulated sessions / 1,311 turns, Hermes runtime, exact-prefix cache model,
cached input priced at 1/5.4):

| Variant | Prefix stability | Cache hit | Uncached tokens | Cost vs naive | Pack p50 / p95 |
|---|---:|---:|---:|---:|---|
| naive-rewrite (re-rendered system prompt + head drop) | 0.0 % | 0.0 % | 14,962,463 | 100 % | 1.61 / 8.18 ms |
| sliding-window (static prefix + head drop) | 100 % | 10.3 % | 13,419,158 | 91.6 % | 1.60 / 8.26 ms |
| cache-aware (Zone A lock + knapsack + DAG + guardrail) | 100 % | 69.1 % | 3,718,819 | 35.2 % | 1.28 / 2.66 ms |

17 dead-end branches collapsed (46,231 tokens of traceback evicted); guardrail precision / recall 100 % (3 injected loops,
0 false positives); −64.8 % cost vs naive-rewrite, −61.6 % vs sliding-window. The remaining misses are the repack turns
themselves (one layout change per ~5 turns) — the price of a bounded window under exact-prefix caching.

Hard blocking of a tool call belongs to the general-plugin `pre_tool_call` hook, not to a context engine — kept as a
separate, optional component for Phase 4 if the steering message proves insufficient.

## Phase 4 — A/B benchmark and release

- Baseline (`context.engine: compressor`) vs engine on real coding tasks, measured by the Phase 1
  telemetry: hit ratio, uncached waste, p50/p95 latency, loop warnings, compaction counts.
- Engineering README, `hermes plugins validate` clean, plugin-catalog compliance
  (`plugin-catalog/README.md` admission policy).

## Observability and control center (`dashboard/`, `launcher.py`)

- `pack_events` — one lightweight row per `select_context()` call (even untouched / fallback): prefix hash (12 chars),
  prefix_stable, repacked, prefix/suffix/budget tokens, blocks selected/dropped, dead-ends pruned, tokens pruned,
  guardrail triggered, pack_ms, fallback_passthrough. `retrieval_events` — one row per memory prefetch / search
  (query preview, mode, hits, top score, latency, top sources). Both fail-safe: a telemetry error never reaches a Hermes turn.
- `cache-aware-context dashboard` — stdlib `ThreadingHTTPServer` on **127.0.0.1 only** (the constructor refuses other hosts; on
  Windows `SO_REUSEADDR` stays off so a second instance can never bind the same port), SQLite opened `mode=ro` + `query_only`,
  `GET /api/snapshot` (sessions, KPIs, recent events, memory index int8 vs float32 MB) and `GET /api/stream` (SSE: pushes only
  when `PRAGMA data_version` / row counts change, heartbeat every 15 s, `event: shutdown` on stop). Single-file dark UI
  (`static/index.html`): inline SVG charts, anomaly badges, expandable per-event inspector, Mask IDs toggle; every dynamic
  string goes through `textContent`. `cache-aware-context watch` = the same summary in the terminal.
- **Security model**: per-process CSRF token (`secrets.token_urlsafe(24)`) injected into the served HTML and required in
  `X-HUD-Token` on every `POST`; `Host` must be loopback and an `Origin`, when present, must be a loopback origin — otherwise
  `403`. State changes (`POST /api/control/mode`, `/api/control/restart-gateway`) run the resolved `hermes` executable with
  `shell=False` and a timeout, only for allowlisted values (`context.engine` ∈ {cache-aware-context, cache-aware-telemetry,
  compressor}, `memory.provider` ∈ {cache-aware-memory, none}); `config.yaml` is only ever *read* (tiny line parser for the
  two keys shown). `POST /api/shutdown` stops SSE loops and the accept loop, then releases the port. Single instance: before
  binding, `GET /api/health` is probed — our HUD → open the browser and exit 0; a foreign process → error, exit 1. Launched
  without a console (`pythonw.exe`), startup errors go to `%LOCALAPPDATA%\cache-aware-context\hud.log`.
- **Dynamic stream**: `/api/stream?interval=<s>` (clamped server-side to [0.5, 10]) re-probes *both* DBs every tick
  (`PRAGMA data_version` + row counts), so a DB created or migrated while the HUD runs shows up without a restart; each
  snapshot carries the live `control` status (engine, provider, chunk count). The UI adds a `synced Ns ago` ticker, a
  `1s/2s/5s/Pause` cadence selector, a dynamic tab title (`94.2% · LOCKED · Cache-Aware HUD`, `STOPPED · …` after Power Off)
  and an emerald flash when new API calls / pack events arrive.
- **Read-only search + assets**: `GET /api/memory/search?q=&mode=hybrid|bm25|vector&k=` (k ≤ 25, q ≤ 500 chars) runs the real
  `HybridEngine(read_only=True)` over `memory.db` (same scoring as the provider, cached per process and reloaded on
  `data_version`; a missing DB is never created). `GET /favicon.ico` and `GET /assets/app-icon.png` serve only the
  allowlisted files under `docs/assets/` (no path traversal). `build-icon` (`icons.py`) resizes the PNG with Windows GDI+
  via PowerShell and packs the 256/64/48/32/16 PNG frames into the ICO with stdlib `struct`.
- **Hermes history importer** (`telemetry/hermes_importer.py`, schema 4): `state.db` is opened strictly read-only
  (`mode=ro` + `PRAGMA query_only=ON`, never created or migrated); each past session becomes ONE `sessions` row + ONE
  aggregate `api_calls` row tagged `source='hermes_history'` (plugin rows stay `'live_plugin'`, schema-4 additive columns).
  Idempotent (`INSERT OR IGNORE` on `(hermes_home, session_id)`), never clobbers a live-recorded session, counts only in
  its reports. `--include-memory` chunks past user/assistant text (desktop/cli/tui/local sessions, `active=1`, no
  `display_kind`, ≥ 40 chars) into `memory.db` under `history/<sha256(id)[:12]>/m-<ms>-<id8>.md` — content-hash dedupe
  makes re-runs no-ops. Also exposed as `POST /api/control/import-hermes` (token + loopback) from the control drawer.
- **HUD v3 design contract** (`dashboard/static/index.html`): canvas `#08090C` / cards `#101217` / elevated `#161922`,
  hairline borders + top specular edge; KPI values off-white tabular, colour only on pills/badges/3D layers (emerald =
  locked cache & savings, violet = knapsack/hybrid, amber = repacks/warnings, red = misses); `--spring` easing for drawer,
  tab underline and row expansion; 350 ms rAF numeric tweening with a `setTimeout` fallback (rAF is paused in hidden tabs);
  spotlight on hero cards; all motion gated by `prefers-reduced-motion`. One USD model (`GLM_RATES_USD_PER_M`) drives
  `% saved`, `$ saved` and the subline; `cost_engine/cost_naive` are legacy token units only. The context stack is pure
  CSS 3D (`rotateX(56deg) rotateZ(-36deg)`, slab thickness ∝ share of budget, ±5° parallax, hover lift 12 px) with a flat
  fallback; charts never mix scales (segmented API/pack toggle, each with its own labelled axis and dashed p50).
- `cache-aware-context install-shortcut` (`launcher.py`) — Windows Desktop shortcut via PowerShell `WScript.Shell` COM; every
  path travels through environment variables, nothing machine-specific in source. `.lnk` files are git-ignored.

## Operational constraints

- In-process plugins run in Hermes's isolated runtime (**Python 3.14.9, numpy 2.5.5** on this
  machine, not the 3.11 dev venv). Phase 1 is stdlib-only; Phase 2 uses stdlib + `numpy`.
- The telemetry and memory DBs live outside any synced folder (cloud-sync SQLite locks); WAL + busy
  timeout for desktop app + CLI + gateway writers.
- `plugins.isolation: host` (remote proxy) is untested; the active home uses `in_process`.
- Config-driven activation needs a gateway/app restart **and a new session**: the engine/provider is
  chosen once per agent build and the gateway's agent cache ignores `context.engine` (see
  `docs/PHASE1_BASELINE_NOTES.md`).
