"""Pure Python vs NumPy vs Rust (PyO3) speed benchmark on synthetic corpora (10 000 / 50 000 chunks, 384-dim).

Measures, per backend, the hot paths of the engine: code tokenisation, BM25 index build + top-k query, int8 vector
index build + top-k query, exact 0/1 knapsack DP, RRF fusion. The Python numbers are the pure-Python/NumPy backend
(``CACHE_AWARE_NATIVE=0``); the Rust column appears only when the compiled wheel is loaded — nothing is extrapolated.

    .venv/Scripts/python.exe benchmarks/bench_rust_vs_python.py                 # both backends (re-exec per backend)
    .venv/Scripts/python.exe benchmarks/bench_rust_vs_python.py --sizes 10000 --backend rust
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from cache_aware_context import _native
from cache_aware_context.packer.prefix_packer import Block, knapsack_select
from cache_aware_context.retrieval.bm25 import BM25Index
from cache_aware_context.retrieval.embedder import HashedNgramEmbedder
from cache_aware_context.retrieval.hybrid import rrf_fuse
from cache_aware_context.retrieval.tokenizer import MODE_CODE, Tokenizer
from cache_aware_context.retrieval.vector_index import Int8VectorIndex

WORDS = [f"w{i}" for i in range(5000)] + ["knapsack", "prefix", "suffix", "budget", "vector", "token", "cache", "pack"]


def _synthetic(n: int, seed: int = 7) -> list[str]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        length = int(rng.integers(40, 400))
        words = rng.choice(WORDS, size=length)
        out.append(" ".join(words) + f" def fn_{i}(x_{i}): return {i}  # camelCase HTTPServer read_file")
    return out


def _p50(values: list[float]) -> float:
    return statistics.median(values)


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]


def measure(size: int, dim: int = 384, queries: int = 50) -> dict[str, float]:
    docs = _synthetic(size)
    tokenizer = Tokenizer(mode=MODE_CODE)
    result: dict[str, float] = {}

    started = time.perf_counter()
    bm25 = BM25Index(tokenizer=tokenizer)
    for i, doc in enumerate(docs):
        bm25.add(f"d{i}", doc, mode=MODE_CODE)
    result["bm25_build_s"] = round(time.perf_counter() - started, 3)

    embedder = HashedNgramEmbedder(dim, tokenizer=tokenizer)
    started = time.perf_counter()
    vectors = np.asarray(embedder.embed(docs), dtype=np.float32)
    result["embed_s"] = round(time.perf_counter() - started, 3)
    index = Int8VectorIndex(dim)
    started = time.perf_counter()
    for start in range(0, size, 2048):
        index.add([f"d{i}" for i in range(start, min(size, start + 2048))], vectors[start:start + 2048])
    result["vector_build_s"] = round(time.perf_counter() - started, 3)

    query_texts = ["knapsack prefix budget", "HTTPServer read_file", f"w{size % 1000} vector token cache"] * (queries // 3 + 1)
    query_vecs = vectors[:queries]
    lat: dict[str, list[float]] = {"bm25": [], "vector": [], "hybrid": [], "tokenize": []}
    for i in range(queries):
        text = query_texts[i % len(query_texts)]
        t0 = time.perf_counter(); bm25.search(text, k=10, mode=MODE_CODE); lat["bm25"].append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter(); index.search(query_vecs[i], k=10); lat["vector"].append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        rrf_fuse({"bm25": [d for d, _ in bm25.search(text, k=100, mode=MODE_CODE)], "vector": [d for d, _ in index.search(query_vecs[i], k=100)]})
        lat["hybrid"].append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter(); tokenizer.tokenize(docs[i], mode=MODE_CODE); lat["tokenize"].append((time.perf_counter() - t0) * 1000)
    for name, values in lat.items():
        result[f"{name}_p50_ms"] = round(_p50(values), 4)
        result[f"{name}_p95_ms"] = round(_p95(values), 4)

    blocks = [Block(block_id=f"b{i}", token_cost=int(v), utility=float((i * 7919) % 97) / 10 + 0.1, order=i) for i, v in enumerate(np.random.default_rng(3).integers(20, 2000, 300))]
    started = time.perf_counter()
    selection = knapsack_select(blocks, 18_000)
    result["knapsack_300x18k_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", default="10000,50000")
    parser.add_argument("--backend", choices=("both", "python", "rust"), default="both")
    parser.add_argument("--out", help="write the numbers as JSON")
    args = parser.parse_args(argv)
    sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
    backends = ["python"] if args.backend == "python" else (["rust"] if args.backend == "rust" else ["python", "rust"])
    if "rust" in backends and _native.rust is None and args.backend != "rust":
        backends = ["python"]

    rows: dict[str, dict[int, dict]] = {}
    for backend in backends:
        rows[backend] = {}
        for size in sizes:
            if backend == _native.active_backend():
                rows[backend][size] = measure(size)
            else:  # re-exec in the other backend via the env switch
                env = {**os.environ, "CACHE_AWARE_NATIVE": "0" if backend == "python" else "1"}
                proc = subprocess.run([sys.executable, __file__, "--sizes", str(size), "--backend", backend, "--out", "-"], capture_output=True, text=True, env=env, check=True)
                rows[backend][size] = json.loads(proc.stdout)[backend][str(size)]
    if args.out == "-":  # machine-readable child run (the parent parses stdout)
        print(json.dumps(rows))
        return 0
    metrics = ["tokenize_p50_ms", "bm25_build_s", "bm25_p50_ms", "bm25_p95_ms", "vector_build_s", "vector_p50_ms", "hybrid_p50_ms", "knapsack_300x18k_ms"]
    print("\n| Metric | " + " | ".join(f"{b} @ {s:,}" for s in sizes for b in backends) + " |\n|---|" + "---|" * (len(sizes) * len(backends)))
    for metric in metrics:
        cells = []
        for size in sizes:
            for backend in backends:
                v = rows[backend][size].get(metric)
                cells.append("—" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v)))
        print(f"| {metric} | " + " | ".join(cells) + " |")
    if len(backends) == 2:
        print("\n| Speedup (python / rust) | " + " | ".join(f"@ {s:,}" for s in sizes) + " |\n|---|" + "---|" * len(sizes))
        for metric in ("tokenize_p50_ms", "bm25_p50_ms", "vector_p50_ms", "hybrid_p50_ms", "knapsack_300x18k_ms"):
            cells = []
            for size in sizes:
                py, ru = rows["python"][size].get(metric), rows["rust"][size].get(metric)
                cells.append("—" if not py or not ru else f"{py / ru:.1f}×")
            print(f"| {metric} | " + " | ".join(cells) + " |")
    else:
        print(f"\nBackend measured: {backends[0]} ({_native.active_backend()}); the Rust core is {'loaded' if _native.rust else 'NOT compiled on this machine — build it with `maturin develop --release` (see docs/BENCHMARKS_RUST.md)'}")
    if args.out and args.out != "-":
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
