# Cache-Aware-Context

A native, cache-aware **Context Engine** and **Hybrid Memory Provider** plugin for
[Hermes Agent](https://github.com/NousResearch/hermes-agent): prompt-cache hit rates > 90 %, no repetitive
tool-call / marathon-thinking loops, from-scratch hybrid retrieval for long-context models (GLM-5.4 first).
Zero-framework core — Python stdlib, `numpy`, `sqlite3`.

**Status: Phase 1 — telemetry pass-through (done).** The plugin behaves exactly like the built-in
compressor and records the prompt-cache / token / tool-call / latency baseline that Phases 2–4 are
measured against. See [`ARCHITECTURE.md`](ARCHITECTURE.md) and the verified Hermes contract in
[`docs/HERMES_PLUGIN_CONTRACT.md`](docs/HERMES_PLUGIN_CONTRACT.md).

## How it works (Phase 1)

Hermes loads a user context engine from `$HERMES_HOME/plugins/<name>/` when `context.engine` names it.
`cache-aware-context deploy` installs `cache-aware-telemetry` there as a self-contained directory
(thin `__init__.py` + `plugin.yaml` + a vendored stdlib-only copy of the package). The engine wraps the
agent's stock compressor: every compaction verb is delegated, request bytes are never changed
(`select_context()` returns `None`), and telemetry is written to SQLite outside any synced folder.

| Recorded | Where |
|---|---|
| Per API call: prompt / cached / uncached / completion / cache-write / reasoning tokens, cache hit ratio, latency (ms) | `api_calls` |
| Per turn: tool-call hashes, repetition, loop warnings, exit reason | `turns`, `loop_warnings` |
| Per session: model, platform, counts, start/end | `sessions` |
| Compaction attempts (trigger, tokens, committed) | `compactions` |

DB: `%LOCALAPPDATA%\cache-aware-context\telemetry.db` (`CACHE_AWARE_CONTEXT_DB` to override).

## Quick start

```bash
cd "C:\Users\Admin\OneDrive - Florian Elmazi\Documenti\ProgettiAtigravity\Cache-Aware Context"
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"

# 1) install the plugin into the active Hermes home (inert until step 2)
.venv/Scripts/python.exe -m cache_aware_context deploy

# 2) activate — takes effect on the next session (CLI: /reset or relaunch; Desktop: new chat)
hermes config set context.engine cache-aware-telemetry

# 3) use Hermes normally, then read the baseline
.venv/Scripts/python.exe -m cache_aware_context report          # table
.venv/Scripts/python.exe -m cache_aware_context report --json   # machine-readable

# revert any time
hermes config set context.engine compressor
```

`report` prints one row per session (turns, calls, prompt/cached tokens, hit %, uncached waste, p50/p95 ms,
tool calls, repetition %, loop warnings) plus an aggregate summary.

## Development

```bash
.venv/Scripts/python.exe -m pytest                 # 69 tests, mocked payloads shaped like the real contract
# end-to-end through the REAL Hermes loader (temp HERMES_HOME, read-only on the installation)
"<hermes runtime python>" scripts/verify_hermes_load.py --hermes-src "C:\Users\Admin\AppData\Local\hermes\hermes-agent"
```

Layout: `src/cache_aware_context/{telemetry,plugin,hermes_plugin}`, `tests/`, `docs/`, `scripts/`.
Rules for agent sessions: [`AGENTS.md`](AGENTS.md).

## Roadmap

- **Phase 2** — from-scratch hybrid retrieval: BM25 inverted index + int8-quantized dense index (numpy) + RRF, with synthetic latency/recall benchmarks.
- **Phase 3** — prefix-stable context packer (static prefix + 0/1-knapsack dynamic suffix), session DAG pruning, deterministic loop guardrail.
- **Phase 4** — end-to-end A/B benchmark suite (baseline vs engine) and plugin-catalog compliance.

License: MIT.
