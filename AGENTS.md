# AGENTS.md — rules for every agent session on this repository

## Public-repo security rule (permanent)

This is a **public GitHub repository**. Never commit or print into tracked files:

- secrets, API keys, bearer tokens, `.env` values or raw prompt contents;
- real session / conversation IDs, PIDs, personal timestamps or logs from a machine;
- personal email addresses, personal names, or names of unrelated repositories;
- local machine paths (Windows user-profile paths, cloud-sync folder names, the local Hermes data
  directory, install hashes). Use `<REPO_ROOT>`, `$HERMES_HOME`, `<path-to-hermes-agent>` instead.

`tests/test_repo_hygiene.py` enforces this on every `git ls-files` entry — if it fails, sanitize, do not
exclude the file.

## Workspace (exclusive)

- Project directory: `<REPO_ROOT>` — the directory containing this file (`git rev-parse --show-toplevel`).
  The path may contain spaces — always quote it in shell commands; run tools with this directory as cwd.
- Everything for this project lives here. Do not create files elsewhere except the runtime databases
  (`%LOCALAPPDATA%\cache-aware-context\*.db`, overridable with `CACHE_AWARE_CONTEXT_DB` /
  `CACHE_AWARE_MEMORY_DB`).

## Git (non-negotiable)

- The ONLY remote is `origin = https://github.com/ffazecaldy/Cache-Aware-Context.git`. Before every push run
  `git remote -v` and `git status` and confirm that origin is exactly that URL and that nothing unwanted is staged.
- Never commit, modify or push to any other repository in the workspace (including the upstream
  `hermes-agent` checkout — it is **read-only reference**).
- Never commit `.venv/`, `__pycache__/`, `*.db`, `*.sqlite*`, `.env`, logs, `.pytest_cache/` (see `.gitignore`).
  Never commit `.env` files of any kind.
- Commit identity: `ffazecaldy <ffazecaldy@users.noreply.github.com>` (set locally in this repo).
- Commit style: conventional (`feat:`, `fix:`, `docs:`, `chore:`, `refactor:`, `chore(security):`), concise subject.
- Push with the stored credential helper: `git -c credential.helper= -c credential.helper=store push origin main`.

## Engineering constraints

- Zero-framework core: Python 3.11+ standard library, `numpy`, `sqlite3` only. No LangChain, LlamaIndex,
  Mem0, Chroma, Qdrant, FAISS or any RAG/agent wrapper. Algorithms (BM25, int8 quantized vectors, RRF,
  knapsack packing, DAG pruning, loop detection) are implemented from scratch.
- Packaging: `pyproject.toml` with `src/` layout (`src/cache_aware_context/`), package name `cache-aware-context`,
  import name `cache_aware_context`. Virtualenv `.venv/` (Python 3.11) inside the project directory.
- Phase 1 runtime code stays stdlib-only; Phase 2+ (`retrieval/`, `packer/`) may use `numpy` only. Everything
  runs inside the Hermes process (see below) — never add a dependency without checking it exists in the
  Hermes runtime.
- Do not guess Hermes interfaces. The verified contract is in `docs/HERMES_PLUGIN_CONTRACT.md`; the
  read-only source is `<path-to-hermes-agent>` (the local hermes-agent checkout). Update the doc when you
  verify something new; cite file and line.
- Telemetry must be fail-open (never raise into the agent loop); databases never inside the repo or a
  cloud-synced folder.
- Small, verifiable steps. If a command or test fails 3 times in a row: stop, diagnose the root cause, report.

## Runtime facts (verified 2026-12-30)

- Active Hermes home: `$HERMES_HOME` (config `$HERMES_HOME/config.yaml`, user plugins `$HERMES_HOME/plugins/`);
  isolation `in_process` (default).
- Hermes runs in-process plugins in its isolated per-data-root runtime (`installs/<install-id>/environments/
  <runtime-hash>/venv`): Python 3.14.9, numpy 2.5.5. The checkout's own `venv` (3.11) is a dev venv only.
- Context engines are activated by `context.engine: <name>` in config.yaml — no `plugins.enabled` entry.
- A process that sets `HERMES_HOME` to a different data root gets re-launched by the Hermes bootstrap
  into another interpreter; use `HERMES_DISABLE_LAZY_INSTALLS=1` + `sys._hermes_relaunched = True` in scripts.

## Commands

```bash
# in <REPO_ROOT>
uv venv --python 3.11 .venv                                   # once
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"  # once / after dependency changes
.venv/Scripts/python.exe -m pytest                            # unit suite incl. tests/test_repo_hygiene.py

# deploy ALL plugins into a Hermes home (self-contained copies; re-run after code changes; config untouched)
.venv/Scripts/python.exe -m cache_aware_context deploy          # default: $HERMES_HOME
.venv/Scripts/python.exe -m cache_aware_context deploy --hermes-home "<path>"

# enable (config only; gateway/app restart + NEW session required — the engine is chosen per agent build):
#   hermes config set context.engine cache-aware-context     (unified: telemetry + packer + guardrail)  OR
#   hermes config set context.engine cache-aware-telemetry   (Phase 1 pass-through only)  — choose ONE
#   hermes config set memory.provider cache-aware-memory     (optional Phase 2 provider)
# read the baseline / use the hybrid memory
.venv/Scripts/python.exe -m cache_aware_context report [--json] [--limit N]
.venv/Scripts/python.exe -m cache_aware_context index <path> [--include py,md] [--exclude tests,*.pb]
.venv/Scripts/python.exe -m cache_aware_context search "<query>" [--k 10] [--mode hybrid|bm25|vector] [--json]
.venv/Scripts/python.exe -m cache_aware_context dashboard [--port 8765] [--open]   # live HUD, 127.0.0.1 only
.venv/Scripts/python.exe -m cache_aware_context watch [--interval 1.5] [--once]     # compact terminal summary
.venv/Scripts/python.exe -m cache_aware_context install-shortcut [--port 8765]     # Windows Desktop shortcut (.lnk is git-ignored)
.venv/Scripts/python.exe -m cache_aware_context build-icon                         # Windows: app-icon.ico (256/64/48/32/16) from docs/assets/app-icon.png

# NEVER from an agent session (they touch the user's live setup): `hermes config set …`, `hermes gateway restart`,
# the HUD's POST /api/control/* and the Desktop shortcut's target. Tests fake the Hermes CLI (`tests/test_dashboard_control.py`).

# benchmarks (Hermes runtime recommended: Python 3.14.9 / numpy 2.5.5)
.venv/Scripts/python.exe benchmarks/bench_retrieval.py --sizes 10000,50000 --out docs/BENCHMARKS_PHASE2.md
.venv/Scripts/python.exe benchmarks/bench_phase3.py --out docs/BENCHMARKS_PHASE3.md

# end-to-end check through the REAL Hermes loaders (read-only on Hermes; temp HERMES_HOME): 91/91 checks
"<HERMES runtime python>" scripts/verify_hermes_load.py --hermes-src "<path-to-hermes-agent>"
```

## Definition of done for a session

1. `pytest` passes 100 % (including the hygiene guard).
2. `scripts/verify_hermes_load.py` passes (all plugins) when the plugin surface changed, on the Hermes runtime.
3. Docs updated if behaviour or a verified fact changed (`ARCHITECTURE.md`, `docs/HERMES_PLUGIN_CONTRACT.md`,
   `docs/BENCHMARKS_*.md` when the corresponding code changes).
4. Pre-push verification done, conventional commit, pushed to `origin main`.
