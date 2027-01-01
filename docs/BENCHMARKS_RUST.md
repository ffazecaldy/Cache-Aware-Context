# Native Rust core (PyO3) — `crates/cac_core`

Architecture follows Polars / Ruff / Tiktoken: the Hermes plugin stays a thin Python adapter (3.11 … 3.14.9 in-process,
zero runtime dependency on Rust), while the algorithmic hot paths are mirrored into a compiled engine built with
**PyO3 + maturin** (`abi3-py311`: one wheel serves every Python ≥ 3.11, including the Hermes 3.14.9 runtime). When the
wheel is absent every call transparently falls back to the pure-Python/NumPy implementation — identical outputs, slower.

| Kernel (Rust) | Python twin | Dispatch point |
|---|---|---|
| `tokenize_code` — zero-regex camel/Pascal/snake/path splitter | `retrieval/tokenizer.py` (code mode, built-in stopword list) | `Tokenizer.tokenize` (custom stopword lists stay on the Python path) |
| `RustBM25Index` — inverted index, incremental add/remove, Lucene *or* Okapi idf, heap top-k | `retrieval/bm25.py::BM25Index` | `BM25Index.search` (mirror kept in sync on add/remove/load/clear) |
| `RustInt8VectorIndex` — contiguous `Vec<i8>` codes, f64 scales/norms, i32-accumulated dot products, bounded heap top-k | `retrieval/vector_index.py::Int8VectorIndex` (NumPy int8 matmul) | `Int8VectorIndex.search` |
| `knapsack_01` — exact 0/1 DP with the packer's reconstruction tie-break | `packer/prefix_packer.py::_dp_pick` | `knapsack_select` (DP path) |
| `rrf_fuse` | `retrieval/hybrid.py::rrf_fuse` | `rrf_fuse` |
| `prefix_sha256` | `packer/prefix_packer.py::fingerprint_of` | `fingerprint_of` (hashlib fallback for lone surrogates) |

`cache_aware_context._native.active_backend()` reports `"rust"` or `"python"`; it is shown by the CLI (`search`), the
memory provider stats and the HUD's control drawer. `CACHE_AWARE_NATIVE=0` forces the Python backend (A/B, diagnostics).

## Build

**Windows, MSVC toolchain** (needs the Windows 10/11 SDK — `winget install Microsoft.WindowsSDK.10.0.26100` — plus the
"Desktop development with C++" build tools; `rustup`'s default `stable-x86_64-pc-windows-msvc` then links out of the box):

```bat
winget install Rustlang.Rustup                 :: one line, then open a NEW shell (%USERPROFILE%\.cargo\bin on PATH)
.venv\Scripts\python.exe -m pip install maturin
.venv\Scripts\python.exe -m maturin develop --release -m crates\cac_core\Cargo.toml
```

**Windows without the SDK (GNU toolchain, no admin rights)** — what the machine used for the numbers below actually ran
(MinGW-w64 `gcc` from MSYS2 `ucrt64` as the linker; PyO3's abi3 import library is generated from `python3.dll` with `dlltool`):

```bat
rustup toolchain install stable-x86_64-pc-windows-gnu --profile minimal
set "PATH=C:\msys64\ucrt64\bin;%USERPROFILE%\.cargo\bin;%PATH%"
set "RUSTUP_TOOLCHAIN=stable-x86_64-pc-windows-gnu"
set "CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=gcc"
.venv\Scripts\python.exe -m maturin develop --release -m crates\cac_core\Cargo.toml
```

`cargo test --release` inside `crates/cac_core` runs the Rust unit tests (identifier-splitting cases). maturin installs the
compiled module either inside the package (mixed project) or, for this pure-Rust crate, as `_cac_core/_cac_core.pyd` in
`site-packages` — `_native.py` finds both layouts (important for editable installs). Then prove parity and measure:

```bat
.venv\Scripts\python.exe -m pytest tests/test_native_parity.py
.venv\Scripts\python.exe benchmarks\bench_rust_vs_python.py --sizes 10000,50000 --backend both
```

GitHub Actions (`.github/workflows/ci.yml`) builds the wheel on Ubuntu + Windows for Python 3.11 and 3.14 and runs the
parity suite and the benchmark on every push.

## Parity (measured, `tests/test_native_parity.py`, hypothesis, 200 examples per property)

| Kernel | Check | Result |
|---|---|---|
| tokenizer | identical token lists (identifiers, stopword/keyword sentence, custom-stopword bypass) | exact |
| BM25 | same ranking, scores within `1e-9`, same `idf`/`avgdl`/`len`, after add + remove, Lucene and Okapi | exact |
| int8 vectors | same ranking, scores within `1e-9`, dims 8–384, up to 200 rows, add + remove | exact |
| knapsack | identical chosen block set (same reconstruction tie-break), budget-compliant | exact |
| RRF fusion | same order, scores within `1e-12` | exact |
| SHA-256 fingerprint | identical hex to `hashlib` | exact |

## Measured results (this machine, single thread, synthetic corpus, 384-dim `HashedNgramEmbedder`)

| Metric | pure Python @ 10 k | **Rust @ 10 k** | speedup | pure Python @ 50 k | **Rust @ 50 k** | speedup |
|---|---|---|---|---|---|---|
| `tokenize` p50 per doc | 1.065 ms | 0.238 ms | **4.5×** | 1.062 ms | 0.307 ms | **3.5×** |
| BM25 index build | 10.61 s | 6.52 s | 1.6× | 64.77 s | 43.87 s | 1.5× |
| BM25 top-10 query p50 / p95 | 7.71 / 18.30 ms | 3.17 / 10.54 ms | **2.4×** | 57.78 / 122.55 ms | 27.35 / 84.19 ms | **2.1×** |
| int8 vector index build | 0.031 s | 0.088 s | 0.35× | 0.234 s | 0.487 s | 0.48× |
| int8 vector top-10 p50 | 5.57 ms | 1.32 ms | **4.2×** | 29.08 ms | 6.46 ms | **4.5×** |
| hybrid RRF top-10 p50 | 13.74 ms | 3.82 ms | **3.6×** | 89.45 ms | 33.92 ms | **2.6×** |
| exact knapsack 300 items × 18 k budget | 163.5 ms | 8.1 ms | **20.1×** | 167.8 ms | 9.2 ms | **18.3×** |

Reading the numbers honestly: the knapsack DP is the big win (pure-Python loops → compiled, 20×); per-query paths gain
2.4–4.5× because the Rust side replaces the full-`sorted()` over every scored document and NumPy temporaries with a
bounded heap and contiguous `i8` dot products; the BM25 *build* only gains 1.6× because each document is still tokenised and
mirrored through the Python adapter (the Python dictionaries remain the source of truth for persistence); the int8 *build*
is slightly slower because every row is additionally copied into the Rust index (`tobytes()` + one PyO3 call, ≈ 6 µs/row).
Raw numbers: `docs/audit/rust_vs_python.json` (10 000 and 50 000 chunks; built with the GNU toolchain, `rustc 1.101.0`, opt-level 3 + thin LTO).
