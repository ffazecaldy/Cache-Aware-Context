# AGENTS.md — rules for every agent session on this repository

## Workspace (exclusive)

- Project directory: `C:\Users\Admin\OneDrive - Florian Elmazi\Documenti\ProgettiAtigravity\Cache-Aware Context`
  (the path contains spaces — always quote it in shell commands; run tools with this directory as cwd).
- Everything for this project lives here. Do not create files elsewhere except the runtime telemetry DB
  (`%LOCALAPPDATA%\cache-aware-context\telemetry.db`, overridable with `CACHE_AWARE_CONTEXT_DB`).

## Git (non-negotiable)

- The ONLY remote is `origin = https://github.com/ffazecaldy/Cache-Aware-Context.git`. Before every push run
  `git remote -v` and `git status` and confirm that origin is exactly that URL and that nothing unwanted is staged.
- Never commit, modify or push to any other repository in the workspace (`DeepResearcher`, `ElysiumHarness`,
  `ascent`, `ASCEBT`, upstream `hermes-agent`, …). The local hermes-agent checkout is **read-only reference**.
- Never commit `.venv/`, `__pycache__/`, `*.db`, `*.sqlite*`, `.env`, logs, `.pytest_cache/` (see `.gitignore`).
  Never commit `.env` files of any kind.
- Commit identity: `ffazecaldy <ffazecaldy@users.noreply.github.com>` (set locally in this repo).
- Commit style: conventional (`feat:`, `fix:`, `docs:`, `chore:`, `refactor:`), concise subject.
- Push with the stored credential helper: `git -c credential.helper= -c credential.helper=store push origin main`.

## Engineering constraints

- Zero-framework core: Python 3.11+ standard library, `numpy`, `sqlite3` only. No LangChain, LlamaIndex,
  Mem0, Chroma, Qdrant, FAISS or any RAG/agent wrapper. Algorithms (BM25, int8 quantized vectors, RRF,
  knapsack packing, DAG pruning, loop detection) are implemented from scratch.
- Packaging: `pyproject.toml` with `src/` layout (`src/cache_aware_context/`), package name `cache-aware-context`,
  import name `cache_aware_context`. Virtualenv `.venv/` (Python 3.11) inside the project directory.
- Phase 1 runtime code stays stdlib-only; Phase 2 (`retrieval/`) may use `numpy` only. Both run inside the
  Hermes process (see below) — never add a dependency without checking it exists in the Hermes runtime.
- Do not guess Hermes interfaces. The verified contract is in `docs/HERMES_PLUGIN_CONTRACT.md`; the
  read-only source is `C:\Users\Admin\AppData\Local\hermes\hermes-agent`. Update the doc when you verify
  something new; cite file and line.
- Telemetry must be fail-open (never raise into the agent loop); telemetry DB never inside the repo or OneDrive.
- Small, verifiable steps. If a command or test fails 3 times in a row: stop, diagnose the root cause, report.

## Runtime facts (verified 2026-12-30)

- Active Hermes home: `HERMES_HOME=C:\Users\Admin\AppData\Local\hermes`; config `…\hermes\config.yaml`;
  user plugins `…\hermes\plugins\`; isolation `in_process` (default).
- Hermes runs in-process plugins in its isolated runtime: Python 3.14.9, numpy 2.5.5
  (`installs\902a4fe5d10abbac\environments\2e638c31…\venv`). The `hermes-agent\venv` (3.11) is a dev venv.
- Context engines are activated by `context.engine: <name>` in config.yaml — no `plugins.enabled` entry.
- A process that sets `HERMES_HOME` to a different data root gets re-launched by the Hermes bootstrap
  into another interpreter; use `HERMES_DISABLE_LAZY_INSTALLS=1` + `sys._hermes_relaunched = True` in scripts.

## Commands

```bash
# in the project directory
uv venv --python 3.11 .venv                                   # once
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"  # once / after dependency changes
.venv/Scripts/python.exe -m pytest                            # unit suite (167 tests)

# deploy BOTH plugins into a Hermes home (self-contained copies; re-run after code changes; config untouched)
.venv/Scripts/python.exe -m cache_aware_context deploy          # default: $HERMES_HOME
.venv/Scripts/python.exe -m cache_aware_context deploy --hermes-home "<path>"

# enable (config only; gateway/app restart + NEW session required — the engine is chosen per agent build):
#   hermes config set context.engine cache-aware-telemetry   ·   hermes config set memory.provider cache-aware-memory
# read the baseline / use the hybrid memory
.venv/Scripts/python.exe -m cache_aware_context report [--json] [--limit N]
.venv/Scripts/python.exe -m cache_aware_context index <path> [--include py,md] [--exclude tests,*.pb]
.venv/Scripts/python.exe -m cache_aware_context search "<query>" [--k 10] [--mode hybrid|bm25|vector] [--json]

# benchmarks (Hermes runtime recommended: Python 3.14.9 / numpy 2.5.5)
.venv/Scripts/python.exe benchmarks/bench_retrieval.py --sizes 10000,50000 --out docs/BENCHMARKS_PHASE2.md

# end-to-end check through the REAL Hermes loaders (read-only on Hermes; temp HERMES_HOME): 55/55 checks
"<HERMES runtime python>" scripts/verify_hermes_load.py --hermes-src "C:\Users\Admin\AppData\Local\hermes\hermes-agent"
```

## Definition of done for a session

1. `pytest` passes 100 %.
2. `scripts/verify_hermes_load.py` passes (both plugins) when the plugin surface changed, on the Hermes runtime.
3. Docs updated if behaviour or a verified fact changed (`ARCHITECTURE.md`, `docs/HERMES_PLUGIN_CONTRACT.md`,
   `docs/BENCHMARKS_PHASE2.md` when retrieval code changes).
4. Pre-push verification done, conventional commit, pushed to `origin main`.
