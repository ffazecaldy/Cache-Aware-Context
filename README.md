<div align="center">

<img src="docs/assets/architecture-banner.png" width="860" alt="Cache-Aware Context architecture: an immutable KV prefix (95% cache hit) feeds a dynamic suffix that a knapsack packer builds from BM25 lexical and int8 vector + RRF retrieval">

# Cache-Aware Context

**A native, cache-aware Context Engine and Hybrid Memory Provider plugin for
[Hermes Agent](https://github.com/NousResearch/hermes-agent) — engineered for long-context reasoning
models (GLM-5.4 first).**

Prompt-cache hit rates above 90 % · no repetitive tool-call / marathon-thinking loops ·
from-scratch hybrid retrieval. Zero-framework core: Python stdlib, `numpy`, `sqlite3`.

[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f?labelColor=1c2333)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white&labelColor=1c2333)](pyproject.toml)
[![Hermes Agent plugin](https://img.shields.io/badge/Hermes-Agent%20plugin-5865F2?logoColor=white&labelColor=1c2333)](https://github.com/NousResearch/hermes-agent)
[![Phase 3 · prefix-stable packer](https://img.shields.io/badge/Phase-3%20·%20prefix-stable%20packer-2da44f?labelColor=1c2333)](ARCHITECTURE.md)
[![Tests](https://img.shields.io/badge/pytest-323%20passed-2da44f?labelColor=1c2333)](tests/)
[![Real loader](https://img.shields.io/badge/Hermes%20loader-91%2F91%20checks-2da44f?labelColor=1c2333)](scripts/verify_hermes_load.py)

</div>

## Why

Long agent sessions lose time and money on three things this plugin removes:

| Problem | What Cache-Aware Context does | Phase |
|---|---|---|
| **Cold prompt caches** — every rewrite of the context prefix re-sends the whole prompt uncached | Measures the real hit rate first, then locks an immutable prefix and packs only a dynamic suffix | 1 → 3 |
| **Repetitive tool-call / marathon-thinking loops** | Deterministic tool-call hashing flags repeated calls and repeated sequences; a circuit-breaker steering message breaks the loop | 1 → 3 |
| **Weak retrieval inside long contexts** | From-scratch hybrid engine — BM25 + int8-quantized vectors + Reciprocal Rank Fusion — as a Hermes `MemoryProvider` and CLI | 2 |

Zero frameworks: no LangChain, LlamaIndex, Mem0, Chroma, Qdrant or agent wrappers. The Hermes
contract every phase builds on is **verified against the real loader**, not assumed
([`docs/HERMES_PLUGIN_CONTRACT.md`](docs/HERMES_PLUGIN_CONTRACT.md)).

## Phase 1 — telemetry pass-through

Hermes loads a user context engine from `$HERMES_HOME/plugins/<name>/` when `context.engine` names it.
`cache-aware-context deploy` installs `cache-aware-telemetry` there as a self-contained directory
(thin `__init__.py` + `plugin.yaml` + a vendored copy of the package). The engine wraps the agent's stock
compressor: every compaction verb is delegated, request bytes are **never** changed (`select_context()`
returns `None`), and telemetry is written to SQLite outside any synced folder.

| Recorded | Table |
|---|---|
| Per API call — prompt / cached / uncached / completion / cache-write / reasoning tokens, cache-hit ratio, latency (ms) | `api_calls` |
| Per turn — tool-call hashes, repetition, loop warnings, exit reason | `turns`, `loop_warnings` |
| Per session — model, platform, counts, start/end | `sessions` |
| Compaction attempts — trigger, tokens, committed | `compactions` |

Example `report` output (**seeded demo data**, not live traffic):

```
session         model    turns  calls  prompt_tok  cached_tok  hit%    waste_tok  p50ms  p95ms  tools  rep%    warn  started
--------------  -------  -----  -----  ----------  ----------  ------  ---------  -----  -----  -----  ------  ----  -----------
20261230…4e5f6  glm-5.4  2      5      109,900     95,950       87.3%  1,550      910    1,332  0      0.0%   -     12-30 19:00
20261230…1b2c3  glm-5.4  2      4      188,500     185,400      98.4%  0          945    1,354  4      75.0%  1     12-30 18:50

SUMMARY
  sessions=2 session(s)  turns=4  api_calls=9  compactions=0
  prompt_tokens=298,400  cached_tokens=281,350  cache_hit_ratio= 94.3%
  uncached_input_tokens=17,050  uncached_waste_tokens (beyond first prompt)=1,550
  latency p50=910ms  p95=1,420ms
  tool_calls=4  repeated_calls=3  tool_repetition_rate= 75.0%
  loop warnings: turns=1  repeated-sequences=0
```

DB: `%LOCALAPPDATA%\cache-aware-context\telemetry.db` (`CACHE_AWARE_CONTEXT_DB` overrides).
Live GLM-5.4 baseline: not yet captured — see [`docs/PHASE1_BASELINE_NOTES.md`](docs/PHASE1_BASELINE_NOTES.md)
(the live session predated the config change; a gateway restart + new session is required).

## Phase 2 — hybrid retrieval engine

```
Chunker ─► BM25Index (k1=1.5, b=0.75) ─┐
          │                             ├─► RRF fusion  score(d) = Σ w / (60 + rank)
          └► Embedder ─► Int8VectorIndex┘       (optional exponential recency decay)
```

Everything is from scratch on stdlib + NumPy + SQLite: a code-aware tokenizer, an exact BM25 inverted index
with incremental updates and compact SQLite persistence, per-vector **int8 symmetric quantisation** with
int32 integer matmul search (≈3.9× smaller than float32, recall@10 ≈ 0.99 vs the exact float32 index),
structure-aware chunking (Markdown headings, `def`/`class` boundaries, line windows, content-hash dedupe),
a deterministic hashed-ngram embedder (no network) plus a stdlib OpenAI-compatible client, and a Hermes
`MemoryProvider` (`cache-aware-memory`) that indexes turns and compacted context and recalls them through
`prefetch` and the `cache_memory_search` / `cache_memory_add` tools.

Benchmarks on the Hermes runtime (Python 3.14.9, numpy 2.5.5, dim 384, 60 queries) — full table in
[`docs/BENCHMARKS_PHASE2.md`](docs/BENCHMARKS_PHASE2.md):

| chunks | float32 → int8 | p50 BM25 / int8 / hybrid | Recall@10 |
|---:|---|---|---|
| 10,000 | 15.4 → 3.9 MB (3.92×) | 5.7 / 5.5 / 11.1 ms | 0.985 |
| 50,000 | 76.8 → 19.6 MB (3.92×) | 33.6 / 25.3 / 59.0 ms | 0.988 |

```bash
cache-aware-context index "C:\path\to\repo or notes"      # chunk + index (code, markdown, text)
cache-aware-context search "knapsack suffix budget"        # top-10 with per-source ranks (bm25 for the hashed embedder, hybrid for neural ones)
cache-aware-context search "reciprocal rank fusion" --mode hybrid --json
```

## Phase 3 — prefix-stable context packer, DAG pruning, loop guardrail

```
Zone A  PrefixLock ─ system prompt locked once per session (SHA-256 fingerprint, same objects every turn)
Zone B  SessionDAG ─ dead-end debug branches (failed tool loops) collapsed into one auditable lesson
        LoopGuardrail ─ 3 identical calls / repeated cycle → circuit-breaker steering before the user's message
        0/1 knapsack ─ only when over budget: exact DP on 32-token quanta, repack hysteresis, in-place stubs
```

The unified `cache-aware-context` engine subclasses the Phase 1 telemetry engine (every API call / turn still
recorded, compaction still delegated to the stock compressor) and packs the request inside `select_context()`.
It returns `None` (byte-identical request) whenever nothing needs changing and on any error — a live Hermes
session can never be broken by it. Message count and roles never change: low-utility blocks are *stubbed in
place*, so the request stays structurally valid and Zone A is never touched.

Benchmark on 40 simulated coding/debug sessions (1,311 turns, exact-prefix cache model, cached input priced at
1/5.4) — full table in [`docs/BENCHMARKS_PHASE3.md`](docs/BENCHMARKS_PHASE3.md):

| Variant | Prefix stability | Cache hit | Uncached tokens | Cost vs naive |
|---|---:|---:|---:|---:|
| naive-rewrite (re-rendered system prompt + head drop) | 0.0 % | 0.0 % | 14,962,463 | 100 % |
| sliding-window (static prefix + head drop) | 100 % | 10.3 % | 13,419,158 | 91.6 % |
| **cache-aware** | **100 %** | **69.1 %** | **3,718,819** | **35.2 %** |

Plus 17 dead-end branches collapsed (46k tokens of traceback evicted) and 100 % guardrail precision / recall
on injected tool-call loops.

## Live observability HUD + control center

`cache-aware-context dashboard --open` (or the Desktop shortcut) serves the HUD on **127.0.0.1 only**: stdlib HTTP
server, SQLite opened read-only, Server-Sent Events that push only when the DBs change, a per-process CSRF token with strict
loopback `Host`/`Origin` checks on every `POST`, and **zero CDNs** (three.js r160 is vendored under `/vendor/`, 100 % offline).

![Cache-Aware HUD — WebGL Timeline in Studio Light, 1920×1080 (synthetic demo data)](docs/assets/hud-preview.png)

- **WebGL 3D stage** (three.js r160, vendored; satin PBR materials with hairline `EdgesGeometry` outlines, soft shadows, fog)
  with two views that answer one question each. **Timeline** — the latest 32 API calls as slim stacked prisms in strict
  chronological left → right order: the cool emerald/teal base is cached prompt tokens, the thin amber cap is uncached
  tokens, a full coral column is a cache miss; floor labels `Oldest` / `Latest`, reference ticks (`0K`, `250K`, `500K`), a
  legend pill and a glass callout anchored above the latest (or hovered / clicked) call. **Context Flow** — the current pack as
  a three-stage diorama (Zone A locked-prefix monolith · Zone B knapsack plate stack · pruned & int8 memory module) with
  placards projected on the floor in front of each zone. Drag to orbit, scroll to zoom, hover / click to inspect.
- **Demand-driven rendering (0 % idle GPU):** frames are produced only while the camera moves, a tween settles (~0.5 s after
  an SSE update) or the pointer hovers something; the loop pauses as soon as motion settles and whenever the tab is hidden.
  The server mirrors this: `/api/snapshot` is versioned (ETag from the cheap change key, `304` when unchanged) and the SSE
  stream serialises a payload only when the DB rows actually changed.
- **Studio Light (default) / Obsidian Dark** with a one-click toggle (remembered): soft horizon gradient and sky lighting,
  or deep navy-black with rim-lit prisms; glassmorphism everywhere (frosted top bar, bento cards, slide-over drawer).
- **Floating glass controls** over the horizon: `● Live · 2s`, session dropdown (dates, call counts, `live` / `history`),
  `Timeline | Context Flow`, `Light | Dark`, `1s / 2s / 5s / Pause`, a `Rust core` / `Python` backend badge, **Controls**
  (engine & provider switching, Restart Gateway, Import Hermes History, read-only source status), **Mask IDs** (off by
  default, amber when on), Copy Report, Power Off. Keyboard: `1`–`4` tabs, `/` search, `M` mask, `P` pause, `Esc` close.
- **Four bento cards**: *Cache Efficiency* (big hit %, mini-pill distribution of the last 12 calls, three SVG rings — prefix
  lock, cache hit, int8 compression), *Recent Calls Pulse* (`18 of 24` calls ≥ 90 % + one capsule per call: height ∝ tokens,
  colour by class; hover → prism, click → inspect), *Cost & Savings* (one USD model for % and `$ saved`, a coral→emerald
  cost spectrum with triangular pointers for actual vs naive, engine-overhead line), *Context & Memory Matrix* (`Tok | %`
  toggle, three 50-dot matrices for Zone A / Zone B / pruned-memory).
- **Collapsible Deep Dive**: sliding tab underline across *API Calls* (filters `All` / `Misses <50%` / `Slow >15s`,
  `MISS` `SLOW` `HISTORY` `HIT` badges, animated row inspector), *Context Packing & DAG* (`LOCK` `REPACK` `PRUNED` `GUARD`),
  *Hybrid Memory* (retrieval log + read-only Live Index Search with per-source RRF bars) and *External Audit* (the BEIR
  scifact table and the tiktoken replay shipped in `docs/audit/`, served by `/api/audit/summary`). Numbers are
  human-formatted everywhere (`34.8M` with the exact integer on hover, `$39.68 saved`, `22.3 ms` / `9.8s`); all motion is
  spring-eased (`cubic-bezier(.16,1,.3,1)`) and disabled under `prefers-reduced-motion`; the tab title mirrors live health
  (`92.1% · LOCKED · Cache-Aware HUD`).

```bash
cache-aware-context install-shortcut          # Windows: "Cache-Aware Context HUD.lnk" on the Desktop (with the app icon)
cache-aware-context build-icon                # rebuild docs/assets/app-icon.ico (256/64/48/32/16) from app-icon.png
cache-aware-context import-hermes --dry-run   # count past Hermes sessions that would be imported (read-only on state.db)
cache-aware-context import-hermes --include-memory   # import them into telemetry.db (+ past conversations into memory.db)
```

**Read-only Hermes history importer.** Past sessions live in `$HERMES_HOME/state.db`, which the plugin never touched
until now. `import-hermes` opens it strictly read-only (`mode=ro`, `PRAGMA query_only=ON`), turns every historical session
into ONE `sessions` row + ONE aggregate `api_calls` row tagged `source = 'hermes_history'` (plugin rows stay
`'live_plugin'`), never clobbers a session the plugin already recorded live, is idempotent on re-run, and with
`--include-memory` chunks past local conversations (desktop / cli / tui / local sources, superseded and system rows
skipped) into `memory.db` under deterministic `history/<hash>/…` paths — deduplicated by content hash, 100% local, never
printed. The same import runs from the **Import Hermes History** button in the drawer (`POST /api/control/import-hermes`,
token + loopback validated). Nothing leaves the machine and nothing private ever reaches the repository.

The shortcut starts the HUD with **no console window** (`.venv\Scripts\pythonw.exe`), opens the browser, re-uses an
already running instance instead of binding twice, and logs silent startup errors to `%LOCALAPPDATA%\cache-aware-context\hud.log`.
It lives on your machine only (`.lnk` is git-ignored).

## Quick start

```bash
git clone https://github.com/ffazecaldy/Cache-Aware-Context.git
cd Cache-Aware-Context
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"

# 1) install the plugins into the active Hermes home (inert until step 2)
.venv/Scripts/python.exe -m cache_aware_context deploy

# 2) activate — config only; the gateway/desktop must restart, then start a NEW session
hermes config set context.engine cache-aware-context      # unified engine (telemetry + packer + guardrail)
#   or: hermes config set context.engine cache-aware-telemetry   (Phase 1 pass-through only — choose ONE)
hermes config set memory.provider cache-aware-memory       # Phase 2 hybrid memory (optional)
hermes gateway restart                                      # Desktop app: restart the app instead

# 3) use Hermes normally, then read the baseline / query the memory / watch it live
.venv/Scripts/python.exe -m cache_aware_context report          # telemetry table
.venv/Scripts/python.exe -m cache_aware_context search "..."    # what the provider indexed
.venv/Scripts/python.exe -m cache_aware_context dashboard --open   # live local HUD → http://127.0.0.1:8765 (loopback only)
.venv/Scripts/python.exe -m cache_aware_context install-shortcut   # Windows: Desktop shortcut (no console window)
.venv/Scripts/python.exe -m cache_aware_context watch            # compact summary refreshed in the terminal

# revert any time
hermes config set context.engine compressor
hermes config set memory.provider builtin
```

## Roadmap

- [x] **Phase 1 — Telemetry pass-through.** Prompt-cache, token, tool-call, loop and latency baseline; CLI report.
- [x] **Phase 2 — Hybrid retrieval engine.** BM25 + int8-quantized dense index (NumPy) + RRF, structure-aware chunking, pluggable embedders, Hermes `MemoryProvider`, `index`/`search` CLI, reproducible benchmarks.
- [x] **Phase 3 — Prefix-stable context packer.** Zone A SHA-256 lock, exact 0/1-knapsack suffix packing with repack hysteresis, auditable session-DAG dead-end pruning, deterministic loop guardrail — one unified `ContextEngine`.
- [ ] **Phase 4 — A/B benchmark suite** (baseline vs engine on real coding tasks) and plugin-catalog compliance.

## Documentation

| Document | What you'll find |
|---|---|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Phase 1–4 design, data flow, metric definitions, loop signals |
| [`docs/HERMES_PLUGIN_CONTRACT.md`](docs/HERMES_PLUGIN_CONTRACT.md) | The Hermes `ContextEngine` / `MemoryProvider` contract as read from source and exercised through the real loader |
| [`docs/BENCHMARKS_PHASE2.md`](docs/BENCHMARKS_PHASE2.md) | Reproducible retrieval benchmarks (build time, RAM, p50/p95, recall) |
| [`docs/BENCHMARKS_PHASE3.md`](docs/BENCHMARKS_PHASE3.md) | Prefix-stable packing vs naive rewriting / sliding window (hit rate, cost, latency, pruned tokens, guardrail accuracy) |
| [`docs/PHASE1_BASELINE_NOTES.md`](docs/PHASE1_BASELINE_NOTES.md) | Live-telemetry status on GLM-5.4 (z.ai populates cached tokens: ≈97 % hit on a real multi-turn chat) and the exact steps to start the baseline |
| [`docs/EXTERNAL_AUDIT.md`](docs/EXTERNAL_AUDIT.md) | **Independent audit, no self-grading**: BM25 == `rank-bm25` to `1e-17`; knapsack == brute-force optimum (0/3 000 suboptimal after the fix); int8 vs `float64` cosine; **BEIR scifact** nDCG@10 67.9 (BM25) with 100 % top-10 agreement with the reference; `tiktoken` replay of the engine; the three defects the audit found and fixed |
| [`docs/BENCHMARKS_RUST.md`](docs/BENCHMARKS_RUST.md) | Native **Rust core** (`crates/cac_core`, PyO3 + maturin, abi3): kernels, build recipes (MSVC or GNU without the Windows SDK), parity table and the **measured** Python vs Rust benchmark (knapsack **20×**, queries 2.4–4.5×, tokenizer 4.5×) |
| [`AGENTS.md`](AGENTS.md) | Workspace, Git-isolation, public-repo security and zero-framework rules; test and deploy commands |

## Native Rust core (optional accelerator)

`crates/cac_core` compiles the hot paths — code tokenizer, BM25 inverted index, int8 vector top-k, exact 0/1 knapsack, RRF,
SHA-256 prefix fingerprint — into `cache_aware_context._cac_core` (PyO3, `abi3-py311`: one wheel for Python 3.11 … 3.14+,
the Hermes 3.14.9 runtime included). The Python classes stay the source of truth (persistence, plugin contract) and mirror
their state into the compiled engine; **without the wheel everything falls back to pure Python/NumPy with identical
outputs** (`tests/test_native_parity.py`, hypothesis, proves Rust == Python for every kernel — locally and in CI;
`cache_aware_context._native.active_backend()` reports `"rust"` or `"python"` in the CLI, provider stats and HUD).
Measured on one machine (10 000 chunks, 384-dim): exact knapsack **20.1×** faster, hybrid top-10 query **3.6×** (13.7 → 3.8 ms),
int8 vector query 4.2×, BM25 query 2.4×, tokenizer 4.5×; see the table in `docs/BENCHMARKS_RUST.md` for what does *not*
speed up and why.

```bat
winget install Rustlang.Rustup            :: one line (new shell afterwards) — not required for the pure-Python plugin
:: MSVC toolchain needs the Windows SDK; without it use the GNU toolchain (recipe in docs/BENCHMARKS_RUST.md)
.venv\Scripts\python.exe -m pip install maturin
.venv\Scripts\python.exe -m maturin develop --release -m crates\cac_core\Cargo.toml
.venv\Scripts\python.exe -m pytest tests/test_native_parity.py
.venv\Scripts\python.exe benchmarks/bench_rust_vs_python.py --sizes 10000 --backend both
```

## External audit (summary)

Every algorithmic claim is checked against an oracle this repository did not write — see [`docs/EXTERNAL_AUDIT.md`](docs/EXTERNAL_AUDIT.md).

| Claim | Oracle | Result |
|---|---|---|
| BM25 scores & ranking | `rank-bm25.BM25Okapi`, 300 hypothesis corpora | exact (`< 1e-5`, measured `2.8e-17`) |
| 0/1 knapsack optimality & budget | brute force over every subset | 100 % optimal, 0 violations (was 36.4 % suboptimal before the audit) |
| int8 quantisation | exact `float64` cosine | max error 0.0089; Recall@10 0.98–1.00 (0.82–0.91 on near-orthogonal near-ties) |
| IR quality on human judgments | **BEIR scifact**, 5 183 docs / 300 queries | nDCG@10 **67.9** BM25 (reference 68.1, 100 % top-10 agreement); int8 34.7 vs float64 34.9 |
| Zone A byte-for-byte stability | independent SHA-256 + `tiktoken` replay | identical every turn; one flipped byte → repack |

Honest finding: with the zero-dependency `HashedNgramEmbedder` **hybrid RRF scores below BM25** (52.7 vs 67.9 nDCG@10), so the
default mode is now embedder-aware (`bm25` for hashed, `hybrid` for neural embedders).

## Development

```bash
.venv/Scripts/python.exe -m pytest                 # 323 tests — payloads shaped like the real Hermes contract + repo hygiene guard
pip install -e .[audit] && .venv/Scripts/python.exe -m pytest tests/test_external_oracles.py   # external oracles (rank-bm25, brute force, float64)
.venv/Scripts/python.exe benchmarks/bench_external_ir.py      # BEIR scifact with human qrels (cached outside the repo)
.venv/Scripts/python.exe benchmarks/bench_real_replay.py      # tiktoken cl100k_base replay of the engine
.venv/Scripts/python.exe benchmarks/bench_retrieval.py --sizes 10000,50000
.venv/Scripts/python.exe benchmarks/bench_phase3.py --sessions 40
# end-to-end through the REAL Hermes loaders (temp HERMES_HOME; read-only on the installation): 91/91 checks
"<hermes runtime python>" scripts/verify_hermes_load.py --hermes-src "<path-to-hermes-agent>"
```

Layout: `src/cache_aware_context/{telemetry,retrieval,packer,dashboard,plugin,hermes_plugin}` · `tests/` · `benchmarks/` · `docs/` · `scripts/`.

## License

[MIT](LICENSE)
