# Phase 2 benchmarks — hybrid retrieval engine

Generated `2026-12-30 19:20` by `benchmarks/bench_retrieval.py` (seed 7), Python 3.14.9, numpy 2.5.5, Windows-11-10.0.22621-SP0. Dim 384, BM25 k1=1.5 b=0.75, RRF k=60, 60 queries, top-10, candidates 50. HashedNgramEmbedder vectors (deterministic, no network).

| chunks | avg chars | BM25 build (s) | embed (s) | int8 quantize (s) | float32 (MB) | int8 (MB) | ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 839 | 2.54 | 4.81 | 0.034 | 15.4 | 3.9 | 3.92x |
| 50,000 | 840 | 12.75 | 23.80 | 0.159 | 76.8 | 19.6 | 3.92x |

Query latency (ms) and recall:

| chunks | BM25 p50 | BM25 p95 | Int8 p50 | Int8 p95 | Hybrid p50 | Hybrid p95 | query embed (ms) | Recall@10 int8 vs float32 (mean / min) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 5.68 | 7.08 | 5.52 | 5.78 | 11.05 | 12.45 | 0.030 | 0.985 / 0.90 |
| 50,000 | 33.60 | 43.94 | 25.32 | 29.43 | 59.03 | 71.36 | 0.030 | 0.988 / 0.90 |

Notes:

- Build times are single-threaded pure Python (tokeniser, inverted index, feature hashing) plus NumPy vectorised quantisation; they are not comparable to a C++ search library and are not meant to be — the goal is a zero-framework baseline that runs inside the Hermes process.
- `int8 (MB)` = codes + per-vector scale + de-quantised norm; the ratio against the float32 matrix is ~4x by construction.
- Recall@10 compares the int8 index with an exact float32 cosine index built from the *same* vectors (the ground truth available without labels); random high-dimensional near-ties are the only source of disagreement.
- Hybrid latency = BM25 + int8 search + RRF fusion, excluding the query embedding (reported separately; sub-millisecond for the hashed embedder).
