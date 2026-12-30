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
- The Phase 2 engine already exposes the verbs Phase 3 needs: `select_context()` can call
  `HybridEngine.search()` to choose the dynamic suffix, and `on_turn_snapshot` carries the tool-call hashes
  for the loop detector.

## Phase 4 — A/B benchmark and release

- Baseline (`context.engine: compressor`) vs engine on real coding tasks, measured by the Phase 1
  telemetry: hit ratio, uncached waste, p50/p95 latency, loop warnings, compaction counts.
- Engineering README, `hermes plugins validate` clean, plugin-catalog compliance
  (`plugin-catalog/README.md` admission policy).

## Operational constraints

- In-process plugins run in Hermes's isolated runtime (**Python 3.14.9, numpy 2.5.5** on this
  machine, not the 3.11 dev venv). Phase 1 is stdlib-only; Phase 2 uses stdlib + `numpy`.
- The telemetry and memory DBs live outside any synced folder (cloud-sync SQLite locks); WAL + busy
  timeout for desktop app + CLI + gateway writers.
- `plugins.isolation: host` (remote proxy) is untested; the active home uses `in_process`.
- Config-driven activation needs a gateway/app restart **and a new session**: the engine/provider is
  chosen once per agent build and the gateway's agent cache ignores `context.engine` (see
  `docs/PHASE1_BASELINE_NOTES.md`).
