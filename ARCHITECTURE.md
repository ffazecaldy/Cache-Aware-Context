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

## Phase 1 — telemetry pass-through (this repository, done)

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
   location: %LOCALAPPDATA%\cache-aware-context\telemetry.db   (CACHE_AWARE_CONTEXT_DB overrides; never inside OneDrive)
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

## Phase 2 — hybrid retrieval engine (next)

From scratch, no vector DB:

- **BM25** inverted index built in Python: tokenizer → postings (SQLite table or in-memory dict) →
  `idf`/`tf` scoring with `k1=1.2, b=0.75`; deterministic; persisted as BLOB/JSON per corpus.
- **Dense index, int8-quantized**: vectors L2-normalised, scaled per vector (or per corpus), stored as
  `int8` BLOBs; similarity = integer matmul in `numpy` (int8 × int8 → int32) with the scale factors
  re-applied; exact up to quantisation error; brute-force matmul is the reference implementation,
  chunked for memory.
- **Reciprocal Rank Fusion**: `score(d) = Σ_i 1 / (60 + rank_i(d))` over BM25 and dense rankings.
- **Benchmarks**: synthetic corpus/queries; recall@k vs exact brute force, p50/p95 latency, index size.
- **Integration seams** (already in the contract): `select_context()` for request replacement,
  `get_tool_schemas()/handle_tool_call()` for agent-callable search, and a `MemoryProvider`
  (`prefetch()` / `sync_turn()`) for cross-session recall. Embedding acquisition is a design decision
  to make explicitly (local model vs provider API) — never implicit network calls.

## Phase 3 — prefix-stable context packer, DAG pruning, loop guardrail

- **Static prefix**: system prompt + tool schemas + stable instructions, never rewritten mid-session.
- **Dynamic suffix**: candidate blocks (recent turns, summaries, retrieved passages) valued by
  relevance, weighted by tokens, chosen by a **0/1 knapsack** under `budget = context_length − reserve`;
  deterministic tie-breaks so identical inputs give identical requests (cache prefix preserved).
- **Session DAG**: nodes are messages/summaries identified by `message_uid`, edges by lineage
  (`parent_session_id`, compression continuations, absorbed uids); pruning selects a connected
  subgraph inside the budget instead of a flat window.
- **Loop guardrail**: Phase 1's online hashes feed `select_context()`; a `consecutive_run` /
  `sequence_repeat` detection injects a deterministic notice (or prunes the repeated tool output).
  Hard blocking of a tool call belongs to the general-plugin `pre_tool_call` hook, not to a context
  engine — kept as a separate, optional component.
- `prune_tool_results_only()` and `cold_cache`/`turn_start` hints are used to trim re-sent tool output
  only when the provider cache has already expired (no cache break).

## Phase 4 — A/B benchmark and release

- Baseline (`context.engine: compressor`) vs engine on real coding tasks, measured by the Phase 1
  telemetry: hit ratio, uncached waste, p50/p95 latency, loop warnings, compaction counts.
- Engineering README, `hermes plugins validate` clean, plugin-catalog compliance
  (`plugin-catalog/README.md` admission policy).

## Operational constraints

- In-process plugins run in Hermes's isolated runtime (**Python 3.14.9, numpy 2.5.5** on this
  machine, not the 3.11 dev venv). Phase 1 is stdlib-only; Phase 2 may use `numpy` only.
- The telemetry DB lives outside any synced folder (OneDrive SQLite locks); WAL + busy timeout for
  desktop app + CLI + gateway writers.
- `plugins.isolation: host` (remote proxy) is untested; the active home uses `in_process`.
