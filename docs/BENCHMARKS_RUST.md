# Native Rust core (PyO3) — `crates/cac_core`

Architecture follows Polars / Ruff / Tiktoken: the Hermes plugin stays a thin Python adapter (3.11 … 3.14.9 in-process,
zero runtime dependency on Rust), while the algorithmic hot paths are mirrored into a compiled engine built with
**PyO3 + maturin** (`abi3-py311`: one wheel serves every Python ≥ 3.11, including the Hermes 3.14.9 runtime). When the
wheel is absent every call transparently falls back to the pure-Python/NumPy implementation — identical outputs, slower.

| Kernel (Rust) | Python twin | Dispatch point |
|---|---|---|
| `tokenize_code` — zero-regex camel/Pascal/snake/path splitter | `retrieval/tokenizer.py` (code mode) | `Tokenizer.tokenize` |
| `RustBM25Index` — inverted index, incremental add/remove, Lucene *or* Okapi idf, heap top-k | `retrieval/bm25.py::BM25Index` | `BM25Index.search` (mirror kept in sync on add/remove/load/clear) |
| `RustInt8VectorIndex` — contiguous `Vec<i8>` codes, f64 scales/norms, i32-accumulated dot products, bounded heap top-k | `retrieval/vector_index.py::Int8VectorIndex` (NumPy int8 matmul) | `Int8VectorIndex.search` |
| `knapsack_01` — exact 0/1 DP with the packer's reconstruction tie-break | `packer/prefix_packer.py::_dp_pick` | `knapsack_select` (DP path) |
| `rrf_fuse` | `retrieval/hybrid.py::rrf_fuse` | `rrf_fuse` |
| `prefix_sha256` | `packer/prefix_packer.py::fingerprint_of` | `fingerprint_of` (hashlib fallback for lone surrogates) |

`cache_aware_context._native.active_backend()` reports `"rust"` or `"python"`; it is shown by the CLI (`search`), the
memory provider stats and the HUD's control drawer. `CACHE_AWARE_NATIVE=0` forces the Python backend (A/B, diagnostics).

## Build

```bash
# 1. toolchain (one line) — NOT installed on the development machine used for this change set
winget install Rustlang.Rustup            # then open a NEW shell so %USERPROFILE%\.cargo\bin is on PATH
# 2. inside the project venv
.venv\Scripts\python.exe -m pip install maturin
maturin develop --release                 # builds and installs cache_aware_context._cac_core into the venv
# 3. prove parity + measure
.venv\Scripts\python.exe -m pytest tests/test_native_parity.py
.venv\Scripts\python.exe benchmarks/bench_rust_vs_python.py --sizes 10000,50000
```

`cargo test --release` inside `crates/cac_core` runs the Rust unit tests (identifier-splitting cases). GitHub Actions
(`.github/workflows/ci.yml`) builds the wheel on Ubuntu + Windows for Python 3.11 and 3.14 and runs the parity suite and
the benchmark on every push.

## Measured results

**Status of this change set: the Rust toolchain (`rustc`, `cargo`, `maturin`) was NOT installed on the machine that wrote
it, so no Rust timing was measured here and none is claimed.** The crate is complete, the Python adapter falls back to
pure Python/NumPy (verified: the full suite passes with `active_backend() == "python"`), and the parity + benchmark jobs
run in CI. Pure-Python baseline measured locally (synthetic corpus, 384-dim `HashedNgramEmbedder`, laptop, single thread):

| Metric | pure Python / NumPy @ 10 000 chunks | Rust @ 10 000 | Python @ 50 000 | Rust @ 50 000 |
|---|---|---|---|---|
| tokenize p50 (per doc) | 1.20 ms | — | — | — |
| BM25 index build | 13.1 s | — | — | — |
| BM25 top-10 query p50 / p95 | 9.0 / 17.5 ms | — | — | — |
| int8 vector index build | 0.04 s | — | — | — |
| int8 vector top-10 p50 | 6.7 ms | — | — | — |
| hybrid RRF top-10 p50 | 15.9 ms | — | — | — |
| exact knapsack 300 items × 18 k budget | 181 ms | — | — | — |

Reproduce after `maturin develop --release`: `benchmarks/bench_rust_vs_python.py` prints both columns and the speedup
factors (`--out docs/audit/rust_vs_python.json` stores the numbers). Expected direction (not a claim): tokenisation and
the per-query Python overhead (dict traversal, `sorted()` on all scored docs, NumPy temporary allocations) are where the
native path should dominate; the int8 matmul is already NumPy, so its gain is bounded to the top-k and allocation side.
