"""Reproducible Phase 2 benchmark: BM25 + int8 vector index + hybrid RRF.

    .venv/Scripts/python.exe benchmarks/bench_retrieval.py --sizes 10000,50000 --out docs/BENCHMARKS_PHASE2.md

Synthetic corpus (seeded): Python-like functions and Markdown notes built from a technical vocabulary,
so tokenisation, BM25 statistics and hashed embeddings see realistic code/doc text. Measures:

- index build time (BM25 tokenise+add, hashed embedding, int8 quantisation)
- RAM footprint: float32 matrix vs int8 codes (+ scales/norms), MB and compression ratio
- query latency p50 / p95 (ms): BM25, Int8 vector, Hybrid (BM25 + vector + RRF)
- Recall@10 of the int8 index against the exact float32 ground truth (same query vectors)

No network, no model: the deterministic HashedNgramEmbedder (dim 384) produces the vectors.
"""

from __future__ import annotations

import argparse
import datetime as dt
import platform
import random
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
try:
    import numpy as np
    from cache_aware_context.retrieval import BM25Index, FloatVectorIndex, HashedNgramEmbedder, Int8VectorIndex, rrf_fuse
except ImportError:  # running from a checkout without an editable install
    sys.path.insert(0, str(REPO / "src"))
    import numpy as np
    from cache_aware_context.retrieval import BM25Index, FloatVectorIndex, HashedNgramEmbedder, Int8VectorIndex, rrf_fuse

DIM = 384
K = 10
QUERIES = 60
CANDIDATES = 50

TOPICS = ["prompt cache", "knapsack packer", "token budget", "sqlite wal", "vector index", "bm25 inverted index", "rrf fusion",
          "tool call loop", "session dag", "context compression", "embedder", "tokenizer", "chunker", "recency decay", "hermes plugin"]
NOUNS = ["cache", "budget", "index", "vector", "token", "chunk", "session", "query", "ranking", "block", "prefix", "suffix", "hash", "scale", "norm"]
VERBS = ["compute", "build", "search", "pack", "fuse", "quantize", "index", "prune", "cache", "recall", "split", "rank", "serialize", "reload"]
ADJS = ["immutable", "dynamic", "quantized", "deterministic", "hybrid", "stale", "compact", "sparse", "exact", "local"]
TERMS = TOPICS + NOUNS + VERBS + ADJS + ["sqlite", "numpy", "int8", "float32", "python", "markdown", "hashlib", "json", "blob", "rrf", "bm25", "idf", "tf", "p50", "p95", "recall"]
_SYLLABLES = ["cache", "pack", "rank", "fuse", "quant", "index", "tok", "chunk", "sess", "loop", "dag", "embed", "hash", "norm", "scale", "prune", "wal", "vec", "lex", "store"]
# ~2,400 rare snake_case identifiers give the corpus a realistic skewed term distribution
IDENTIFIERS = sorted({f"{a}_{b}_{n}" for a in _SYLLABLES for b in _SYLLABLES for n in (0, 7, 42, 99)} - {f"{a}_{a}_0" for a in _SYLLABLES})


def make_corpus(n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    docs: list[str] = []
    for i in range(n):
        topic = rng.choice(TOPICS)
        local_idents = rng.sample(IDENTIFIERS, 6)
        if i % 3 == 0:  # markdown note
            paras = []
            for _ in range(rng.randint(2, 4)):
                words = [rng.choice(local_idents) if rng.random() < 0.35 else rng.choice(TERMS) for _ in range(rng.randint(25, 60))]
                paras.append(" ".join(words).capitalize() + f". This section explains {topic} in depth.")
            docs.append(f"# {topic.title()} notes\n\n" + "\n\n".join(paras) + "\n")
        else:  # python-like function
            name = rng.choice(local_idents)
            params = ", ".join(rng.choice(local_idents) for _ in range(rng.randint(1, 3)))
            body = "\n".join(f"    {rng.choice(local_idents)}_{k} = {rng.choice(VERBS)}({rng.choice(local_idents)}, {rng.randint(0, 100)})  # {rng.choice(ADJS)} {topic}"
                             for k in range(rng.randint(3, 9)))
            docs.append(f'def {name}({params}):\n    """{topic.title()} — {rng.choice(ADJS)} implementation using {rng.choice(TERMS)} and {rng.choice(TERMS)}."""\n{body}\n    return {rng.choice(local_idents)}\n')
    return docs


def make_queries(docs: list[str], seed: int) -> list[str]:
    rng = random.Random(seed + 1)
    queries: list[str] = []
    for i in range(QUERIES):
        doc = docs[rng.randrange(len(docs))]
        words = [w for w in doc.replace("\n", " ").replace("#", " ").replace("(", " ").split() if w.isalpha() and len(w) > 3]
        if i % 2 == 0:  # lexical: exact words from a document
            queries.append(" ".join(rng.sample(words, min(4, len(words)))))
        else:  # topical: vocabulary words around the document's topic
            queries.append(" ".join(rng.sample(TERMS, 4)))
    return queries


def p50p95(samples: list[float]) -> tuple[float, float]:
    return float(np.percentile(samples, 50)), float(np.percentile(samples, 95))


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def bench_size(n: int, seed: int) -> dict:
    docs = make_corpus(n, seed)
    ids = [f"d{i}" for i in range(n)]
    report: dict = {"n": n, "avg_chars": statistics.fmean(len(d) for d in docs)}

    bm25 = BM25Index()
    start = time.perf_counter()
    for doc_id, text in zip(ids, docs):
        bm25.add(doc_id, text)
    report["bm25_build_s"] = time.perf_counter() - start

    embedder = HashedNgramEmbedder(DIM)
    start = time.perf_counter()
    vectors = np.concatenate([embedder.embed(docs[i:i + 256]) for i in range(0, n, 256)])
    report["embed_s"] = time.perf_counter() - start

    start = time.perf_counter()
    int8 = Int8VectorIndex(DIM)
    int8.add(ids, vectors)
    report["quantize_s"] = time.perf_counter() - start
    exact = FloatVectorIndex(DIM)
    exact.add(ids, vectors)

    report["float32_mb"] = vectors.nbytes / 1e6
    report["int8_mb"] = int8.memory_bytes() / 1e6
    report["ratio"] = report["float32_mb"] / report["int8_mb"]

    queries = make_queries(docs, seed)
    start = time.perf_counter()
    query_vectors = embedder.embed(queries)
    report["embed_query_ms"] = (time.perf_counter() - start) / len(queries) * 1000

    bm25_ms, int8_ms, hybrid_ms, recall = [], [], [], []
    for q, qv in zip(queries, query_vectors):
        _, t = timed(lambda: bm25.search(q, CANDIDATES)); bm25_ms.append(t * 1000)
        _, t = timed(lambda: int8.search(qv, CANDIDATES)); int8_ms.append(t * 1000)

        def hybrid():
            lexical = [d for d, _ in bm25.search(q, CANDIDATES)]
            dense = [d for d, _ in int8.search(qv, CANDIDATES)]
            return rrf_fuse({"bm25": lexical, "vector": dense})[:K]
        _, t = timed(hybrid); hybrid_ms.append(t * 1000)
        truth = {d for d, _ in exact.search(qv, K)}
        approx = {d for d, _ in int8.search(qv, K)}
        recall.append(len(truth & approx) / K)

    report["bm25_p50_ms"], report["bm25_p95_ms"] = p50p95(bm25_ms)
    report["int8_p50_ms"], report["int8_p95_ms"] = p50p95(int8_ms)
    report["hybrid_p50_ms"], report["hybrid_p95_ms"] = p50p95(hybrid_ms)
    report["recall_at_10"] = statistics.fmean(recall)
    report["recall_min"] = min(recall)
    return report


def render(reports: list[dict], meta: dict) -> str:
    lines = [
        "# Phase 2 benchmarks — hybrid retrieval engine",
        "",
        f"Generated `{meta['generated']}` by `benchmarks/bench_retrieval.py` (seed {meta['seed']}), "
        f"Python {meta['python']}, numpy {meta['numpy']}, {meta['platform']}. "
        f"Dim {DIM}, BM25 k1=1.5 b=0.75, RRF k=60, {QUERIES} queries, top-{K}, candidates {CANDIDATES}. "
        "HashedNgramEmbedder vectors (deterministic, no network).",
        "",
        "| chunks | avg chars | BM25 build (s) | embed (s) | int8 quantize (s) | float32 (MB) | int8 (MB) | ratio |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in reports:
        lines.append(f"| {r['n']:,} | {r['avg_chars']:.0f} | {r['bm25_build_s']:.2f} | {r['embed_s']:.2f} | {r['quantize_s']:.3f} | "
                     f"{r['float32_mb']:.1f} | {r['int8_mb']:.1f} | {r['ratio']:.2f}x |")
    lines += [
        "",
        "Query latency (ms) and recall:",
        "",
        "| chunks | BM25 p50 | BM25 p95 | Int8 p50 | Int8 p95 | Hybrid p50 | Hybrid p95 | query embed (ms) | Recall@10 int8 vs float32 (mean / min) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in reports:
        lines.append(f"| {r['n']:,} | {r['bm25_p50_ms']:.2f} | {r['bm25_p95_ms']:.2f} | {r['int8_p50_ms']:.2f} | {r['int8_p95_ms']:.2f} | "
                     f"{r['hybrid_p50_ms']:.2f} | {r['hybrid_p95_ms']:.2f} | {r['embed_query_ms']:.3f} | {r['recall_at_10']:.3f} / {r['recall_min']:.2f} |")
    lines += [
        "",
        "Notes:",
        "",
        "- Build times are single-threaded pure Python (tokeniser, inverted index, feature hashing) plus NumPy vectorised quantisation; "
        "they are not comparable to a C++ search library and are not meant to be — the goal is a zero-framework baseline that runs inside the Hermes process.",
        "- `int8 (MB)` = codes + per-vector scale + de-quantised norm; the ratio against the float32 matrix is ~4x by construction.",
        "- Recall@10 compares the int8 index with an exact float32 cosine index built from the *same* vectors (the ground truth available without labels); "
        "random high-dimensional near-ties are the only source of disagreement.",
        "- Hybrid latency = BM25 + int8 search + RRF fusion, excluding the query embedding (reported separately; sub-millisecond for the hashed embedder).",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", default="10000,50000", help="comma-separated corpus sizes")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default=str(REPO / "docs" / "BENCHMARKS_PHASE2.md"))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
    meta = {
        "generated": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "seed": args.seed,
        "python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(),
    }
    reports: list[dict] = []
    for n in sizes:
        started = time.perf_counter()
        report = bench_size(n, args.seed)
        report["total_s"] = time.perf_counter() - started
        reports.append(report)
        if not args.quiet:
            print(f"[{n:,}] build bm25 {report['bm25_build_s']:.1f}s, embed {report['embed_s']:.1f}s, quantize {report['quantize_s']:.2f}s, "
                  f"int8 {report['int8_mb']:.1f} MB vs float32 {report['float32_mb']:.1f} MB, "
                  f"p50 bm25/int8/hybrid {report['bm25_p50_ms']:.2f}/{report['int8_p50_ms']:.2f}/{report['hybrid_p50_ms']:.2f} ms, "
                  f"recall@10 {report['recall_at_10']:.3f}, total {report['total_s']:.1f}s", flush=True)
    markdown = render(reports, meta)
    print()
    print(markdown)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(markdown, encoding="utf-8")
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
