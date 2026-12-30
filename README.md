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
[![Phase 1 — telemetry](https://img.shields.io/badge/Phase-1%20·%20telemetry-2da44f?labelColor=1c2333)](ARCHITECTURE.md)
[![Tests](https://img.shields.io/badge/pytest-69%20passed-2da44f?labelColor=1c2333)](tests/)

</div>

## Why

Long agent sessions lose time and money on three things this plugin removes:

| Problem | What Cache-Aware Context does | Phase |
|---|---|---|
| **Cold prompt caches** — every rewrite of the context prefix re-sends the whole prompt uncached | Measures the real hit rate first, then keeps an immutable prefix and packs only a dynamic suffix | 1 → 3 |
| **Repetitive tool-call / marathon-thinking loops** | Deterministic tool-call hashing flags repeated calls and repeated sequences; feeds a loop guardrail | 1 → 3 |
| **Weak retrieval inside long contexts** | From-scratch hybrid engine — BM25 + int8-quantized vectors + Reciprocal Rank Fusion — selects what enters each request | 2 |

Zero frameworks: no LangChain, LlamaIndex, Mem0, Chroma, Qdrant or agent wrappers. The Hermes
contract every phase builds on is **verified against the real loader**, not assumed
([`docs/HERMES_PLUGIN_CONTRACT.md`](docs/HERMES_PLUGIN_CONTRACT.md)).

## How it works — Phase 1 (telemetry pass-through)

Hermes loads a user context engine from `$HERMES_HOME/plugins/<name>/` when `context.engine` names it.
`cache-aware-context deploy` installs `cache-aware-telemetry` there as a self-contained directory
(thin `__init__.py` + `plugin.yaml` + a vendored, stdlib-only copy of the package). The engine wraps the
agent's stock compressor: every compaction verb is delegated, request bytes are **never** changed
(`select_context()` returns `None`), and telemetry is written to SQLite outside any synced folder.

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
  completion_tokens=1,620  cache_write_tokens=0  reasoning_tokens=855  total_tokens=300,020
  latency p50=910ms  p95=1,420ms
  tool_calls=4  repeated_calls=3  tool_repetition_rate= 75.0%
  loop warnings: turns=1  repeated-sequences=0
```

DB: `%LOCALAPPDATA%\cache-aware-context\telemetry.db` (`CACHE_AWARE_CONTEXT_DB` overrides).

## Quick start

```bash
cd "C:\Users\Admin\OneDrive - Florian Elmazi\Documenti\ProgettiAtigravity\Cache-Aware Context"
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"

# 1) install the plugin into the active Hermes home (inert until step 2)
.venv/Scripts/python.exe -m cache_aware_context deploy

# 2) activate — config only; the gateway/desktop must restart, then start a NEW session
hermes config set context.engine cache-aware-telemetry
hermes gateway restart            # Desktop app: restart the app instead

# 3) use Hermes normally, then read the baseline
.venv/Scripts/python.exe -m cache_aware_context report          # table
.venv/Scripts/python.exe -m cache_aware_context report --json   # machine-readable

# revert any time
hermes config set context.engine compressor
```

## Roadmap

- [x] **Phase 1 — Telemetry pass-through.** Prompt-cache, token, tool-call, loop and latency baseline; CLI report; verified against the real Hermes loader (33/33 checks, Python 3.14.9 runtime).
- [ ] **Phase 2 — Hybrid retrieval engine.** From-scratch BM25 inverted index + int8-quantized dense index (NumPy) + Reciprocal Rank Fusion, structure-aware chunking, pluggable embedders, a Hermes `MemoryProvider`, synthetic latency/recall benchmarks.
- [ ] **Phase 3 — Prefix-stable context packer.** Immutable static prefix + 0/1-knapsack dynamic suffix, session DAG pruning, deterministic loop guardrail.
- [ ] **Phase 4 — A/B benchmark suite** (baseline vs engine on real coding tasks) and plugin-catalog compliance.

## Documentation

| Document | What you'll find |
|---|---|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Phase 1–4 design, data flow, metric definitions, loop signals |
| [`docs/HERMES_PLUGIN_CONTRACT.md`](docs/HERMES_PLUGIN_CONTRACT.md) | The Hermes `ContextEngine` / `MemoryProvider` contract as read from source and exercised through the real loader (paths, signatures, lifecycle order, `usage_dict` shape, session schema) |
| [`AGENTS.md`](AGENTS.md) | Workspace, Git-isolation and zero-framework rules; test and deploy commands |

## Development

```bash
.venv/Scripts/python.exe -m pytest                 # 69 tests — payloads shaped like the real Hermes contract
# end-to-end through the REAL Hermes loader (temp HERMES_HOME; read-only on the installation)
"<hermes runtime python>" scripts/verify_hermes_load.py --hermes-src "C:\Users\Admin\AppData\Local\hermes\hermes-agent"
```

Layout: `src/cache_aware_context/{telemetry,plugin,hermes_plugin}` · `tests/` · `docs/` · `scripts/`.

## License

[MIT](LICENSE)
