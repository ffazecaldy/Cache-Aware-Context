"""External public IR benchmark — BEIR ``scifact`` (or ``nfcorpus``) with real human relevance judgments.

Evaluates standard IR metrics (**nDCG@10**, **MRR@10**, **Recall@10**) with NOTHING self-written as the reference:

* our BM25 (default Lucene idf and ``okapi`` idf mode) vs **rank-bm25 ``BM25Okapi``** on the identical token streams
  (so the only difference left is the scoring formula) — same tokenizer, same corpus, real human queries;
* our **int8 vector index** vs **exact float64 cosine** (and the float32 index), with ``HashedNgramEmbedder`` by default
  or a real neural embedder through an OpenAI-compatible server (``--embed-url``/``--embed-model``, e.g. Ollama);
* **hybrid RRF** (BM25 + vector) vs each single modality.

The dataset is downloaded once and cached OUTSIDE the repository under ``<data dir>/bench_cache/<name>/`` (never committed).
Only metrics leave this script (``--out`` JSON / markdown on stdout) — no document text.

    .venv/Scripts/python.exe benchmarks/bench_external_ir.py                # hashed-ngram embeddings (no server needed)
    .venv/Scripts/python.exe benchmarks/bench_external_ir.py --embed-url http://127.0.0.1:11434 --embed-model nomic-embed-text
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from cache_aware_context.paths import default_data_dir
from cache_aware_context.retrieval.bm25 import BM25Index
from cache_aware_context.retrieval.embedder import HashedNgramEmbedder, OpenAICompatibleEmbedder
from cache_aware_context.retrieval.hybrid import rrf_fuse
from cache_aware_context.retrieval.tokenizer import MODE_TEXT, Tokenizer
from cache_aware_context.retrieval.vector_index import FloatVectorIndex, Int8VectorIndex

DATASETS = {
    "scifact": ("https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip", 5183, 300),
    "nfcorpus": ("https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip", 3633, 323),
}
K = 10
CANDIDATES = 100


# -- dataset (cached outside the repo) ------------------------------------------------------------------------

def ensure_dataset(name: str) -> Path:
    url, _, _ = DATASETS[name]
    root = default_data_dir() / "bench_cache" / name
    if (root / "qrels" / "test.tsv").exists():
        return root
    root.mkdir(parents=True, exist_ok=True)
    print(f"downloading {name} ({url}) …", file=sys.stderr)
    with urllib.request.urlopen(url, timeout=120) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for member in archive.namelist():
            target = root / member
            if member.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(member))
    if (root / name / "corpus.jsonl").exists():  # the archive carries a top-level <name>/ directory: flatten it
        inner = root / name
        for item in inner.iterdir():
            item.replace(root / item.name)
        inner.rmdir()
    return root


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip() or line.startswith("query-id"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            qid, doc_id, score = parts[0], parts[-2], parts[-1]   # BEIR: qid \t doc_id \t score (trec's 4-col form also accepted)
            if int(score) > 0:
                qrels.setdefault(qid, {})[doc_id] = int(score)
    return qrels


# -- metrics (binary relevance, standard trec_eval definitions) ------------------------------------------------

def evaluate(runs: dict[str, list[str]], qrels: dict[str, dict[str, int]], k: int = K) -> dict[str, float]:
    ndcg = mrr = recall = 0.0
    n = 0
    for qid, relevant in qrels.items():
        ranked = runs.get(qid)
        if ranked is None:
            continue
        n += 1
        gains = [1.0 if doc in relevant else 0.0 for doc in ranked[:k]]
        dcg = sum(gain / math.log2(i + 2) for i, gain in enumerate(gains))
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(relevant))))
        ndcg += dcg / idcg if idcg else 0.0
        mrr += next((1.0 / (i + 1) for i, doc in enumerate(ranked[:k]) if doc in relevant), 0.0)
        recall += sum(gains) / len(relevant)
    return {"nDCG@10": round(100 * ndcg / n, 2), "MRR@10": round(100 * mrr / n, 2), "Recall@10": round(100 * recall / n, 2), "queries": n}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="scifact", choices=sorted(DATASETS))
    parser.add_argument("--embed-url", help="OpenAI-compatible embeddings server (e.g. Ollama http://127.0.0.1:11434)")
    parser.add_argument("--embed-model", help="embedding model name for --embed-url")
    parser.add_argument("--dim", type=int, default=384, help="HashedNgramEmbedder dimension (default 384)")
    parser.add_argument("--out", help="write the metrics (no data) as JSON to this path")
    args = parser.parse_args(argv)
    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        print("rank-bm25 is required for the external reference: pip install -e .[audit]", file=sys.stderr)
        return 1

    root = ensure_dataset(args.dataset)
    corpus = load_jsonl(root / "corpus.jsonl")
    queries = load_jsonl(root / "queries.jsonl")
    qrels = load_qrels(root / "qrels" / "test.tsv")
    query_ids = set(qrels)
    queries = [q for q in queries if q["_id"] in query_ids]
    doc_ids = [doc["_id"] for doc in corpus]
    texts = [f"{doc.get('title', '')}. {doc.get('text', '')}".strip() for doc in corpus]
    print(f"{args.dataset}: {len(corpus)} docs · {len(queries)} judged queries · {sum(len(v) for v in qrels.values())} relevant pairs", file=sys.stderr)

    tokenizer = Tokenizer(mode=MODE_TEXT)
    timings: dict[str, float] = {}
    runs: dict[str, dict[str, list[str]]] = {}

    # our BM25 — both idf modes — on the real corpus
    indexes = {"bm25_lucene": BM25Index(tokenizer=tokenizer, idf_mode="lucene"), "bm25_okapi": BM25Index(tokenizer=tokenizer, idf_mode="okapi")}
    started = time.perf_counter()
    for doc_id, text in zip(doc_ids, texts):
        for index in indexes.values():
            index.add(doc_id, text, mode=MODE_TEXT)
    timings["index_bm25_s"] = round(time.perf_counter() - started, 2)
    for name, index in indexes.items():
        started = time.perf_counter()
        runs[name] = {q["_id"]: [doc_id for doc_id, _ in index.search(q["text"], k=CANDIDATES, mode=MODE_TEXT)] for q in queries}
        timings[f"search_{name}_ms"] = round(1000 * (time.perf_counter() - started) / len(queries), 2)

    # external reference: rank-bm25 on the IDENTICAL token streams (same tokenizer) — isolates the scoring formula
    started = time.perf_counter()
    reference = BM25Okapi([tokenizer.tokenize(text, mode=MODE_TEXT) for text in texts])
    timings["index_rank_bm25_s"] = round(time.perf_counter() - started, 2)
    started = time.perf_counter()
    runs["rank_bm25"] = {}
    for q in queries:
        scores = reference.get_scores(tokenizer.tokenize(q["text"], mode=MODE_TEXT))
        order = sorted(range(len(doc_ids)), key=lambda i: (-float(scores[i]), doc_ids[i]))
        runs["rank_bm25"][q["_id"]] = [doc_ids[i] for i in order[:CANDIDATES] if scores[i] > 0]
    timings["search_rank_bm25_ms"] = round(1000 * (time.perf_counter() - started) / len(queries), 2)

    # vectors: int8 (ours) vs exact float64 cosine (and the float32 index) under the SAME embeddings
    embedder = (OpenAICompatibleEmbedder(args.embed_url, args.embed_model or "", dim=args.dim if not args.embed_url else None) if args.embed_url
                else HashedNgramEmbedder(args.dim, tokenizer=tokenizer))
    started = time.perf_counter()
    doc_vectors = np.asarray(embedder.embed(texts), dtype=np.float32)
    query_vectors = np.asarray(embedder.embed([q["text"] for q in queries]), dtype=np.float32)
    timings["embed_s"] = round(time.perf_counter() - started, 2)
    dim = doc_vectors.shape[1]
    int8 = Int8VectorIndex(dim)
    int8.add(doc_ids, doc_vectors)
    exact = FloatVectorIndex(dim)
    exact.add(doc_ids, doc_vectors)
    unit_docs = doc_vectors.astype(np.float64) / np.maximum(np.linalg.norm(doc_vectors.astype(np.float64), axis=1, keepdims=True), 1e-12)
    started = time.perf_counter()
    runs["vector_int8"] = {q["_id"]: [doc_id for doc_id, _ in int8.search(query_vectors[i], k=CANDIDATES)] for i, q in enumerate(queries)}
    timings["search_vector_int8_ms"] = round(1000 * (time.perf_counter() - started) / len(queries), 2)
    runs["vector_float32"] = {q["_id"]: [doc_id for doc_id, _ in exact.search(query_vectors[i], k=CANDIDATES)] for i, q in enumerate(queries)}
    runs_float64: dict[str, list[str]] = {}
    for i, q in enumerate(queries):
        qv = query_vectors[i].astype(np.float64)
        qv /= max(np.linalg.norm(qv), 1e-12)
        scores = unit_docs @ qv
        order = np.lexsort((np.array(doc_ids), -scores))[:CANDIDATES]
        runs_float64[q["_id"]] = [doc_ids[j] for j in order]
    runs["vector_float64"] = runs_float64

    # hybrid RRF: BM25 (Lucene) fused with the int8 vectors — the production path of HybridEngine
    runs["hybrid_rrf_int8"] = {qid: [doc_id for doc_id, _ in rrf_fuse({"bm25": runs["bm25_lucene"][qid], "vector": runs["vector_int8"][qid]}, k=CANDIDATES)] for qid in runs["bm25_lucene"]}
    runs["hybrid_rrf_float64"] = {qid: [doc_id for doc_id, _ in rrf_fuse({"bm25": runs["bm25_lucene"][qid], "vector": runs["vector_float64"][qid]}, k=CANDIDATES)] for qid in runs["bm25_lucene"]}
    # weighted fusion: how much the (weak) vector modality must be down-weighted to stop hurting BM25
    for weight in (0.25, 0.5):
        runs[f"hybrid_rrf_int8_v{weight}"] = {qid: [doc_id for doc_id, _ in rrf_fuse({"bm25": runs["bm25_lucene"][qid], "vector": runs["vector_int8"][qid]}, k=CANDIDATES, weights={"bm25": 1.0, "vector": weight})] for qid in runs["bm25_lucene"]}

    results = {name: evaluate(run, qrels) for name, run in runs.items()}
    # agreement between our okapi mode and the external reference on real queries (ranking identity up to score ties)
    agree = sum(1 for qid in runs["bm25_okapi"] if runs["bm25_okapi"][qid][:K] == runs["rank_bm25"][qid][:K])
    results["_agreement_top10_bm25_okapi_vs_rank_bm25"] = round(100 * agree / len(runs["bm25_okapi"]), 1)
    summary = {
        "dataset": args.dataset, "docs": len(corpus), "queries": len(queries), "embedder": type(embedder).__name__ + ("" if not args.embed_url else f"({args.embed_model})"),
        "dim": int(dim), "metrics": results, "timings": timings,
        "note": "HashedNgramEmbedder is a lexical hashing embedder (no neural semantics): its vector numbers are the honest ceiling of the zero-dependency default, not of neural embeddings.",
    }
    print(f"\n### {args.dataset} — {len(corpus)} docs, {len(queries)} queries, embedder `{summary['embedder']}` ({dim} d)\n")
    print("| Run | nDCG@10 | MRR@10 | Recall@10 |\n|---|---|---|---|")
    for name, m in results.items():
        if name.startswith("_"):
            continue
        print(f"| `{name}` | {m['nDCG@10']:.1f} | {m['MRR@10']:.1f} | {m['Recall@10']:.1f} |")
    print(f"\nTop-10 agreement our BM25 (okapi) vs rank-bm25: {results['_agreement_top10_bm25_okapi_vs_rank_bm25']}% of queries (identical token streams)")
    print("Timings: " + ", ".join(f"{k}={v}" for k, v in timings.items()))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"metrics written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
