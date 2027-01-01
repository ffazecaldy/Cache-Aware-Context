"""Native-core adapter: backend detection, transparent fallback, dispatch wiring — runs with or without the compiled wheel."""

from __future__ import annotations

import numpy as np
import pytest

from cache_aware_context import _native
from cache_aware_context.packer.prefix_packer import Block, fingerprint_of, knapsack_select
from cache_aware_context.retrieval.bm25 import BM25Index
from cache_aware_context.retrieval.hybrid import HybridEngine, rrf_fuse
from cache_aware_context.retrieval.tokenizer import MODE_CODE, Tokenizer
from cache_aware_context.retrieval.vector_index import Int8VectorIndex
from cache_aware_context.dashboard import control_status


def test_backend_reporting_is_consistent_everywhere():
    backend = _native.active_backend()
    assert backend in ("rust", "python")
    if _native.rust is None:
        assert backend == "python" and _native.native_version() is None
        assert _native.knapsack([1], [1.0], 1) is None and _native.rrf([], 60, None) is None and _native.sha256_pairs([]) is None
        assert _native.tokenize_code("x") is None and _native.new_bm25(1.5, 0.75, "lucene") is None and _native.new_vector(8) is None
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("CACHE_AWARE_NATIVE", "0")
        assert _native._load() is None
    assert control_status(None, config_path="/nonexistent/config.yaml")["native_backend"] == backend


def test_indices_work_and_stay_in_sync_regardless_of_backend(tmp_path):
    rng = np.random.default_rng(5)
    vectors = rng.standard_normal((12, 16)).astype(np.float32)
    index = Int8VectorIndex(16)
    index.add([f"d{i}" for i in range(12)], vectors)
    index.remove("d3")
    index.add(["d7"], vectors[:1])  # replace in place
    assert set(index.doc_ids()) == {f"d{i}" for i in range(12) if i != 3}   # vector ids keep insertion order
    results = dict(index.search(vectors[0], k=12))
    assert set(results) == set(index.doc_ids()) and 0.99 < results["d7"] < 1.01  # d7 now holds a copy of the query vector
    bm25 = BM25Index(tokenizer=Tokenizer(mode=MODE_CODE))
    for i, text in enumerate(["knapsack packer budget", "vector int8 quantized", "prefix lock cache", "knapsack budget"]):
        bm25.add(f"doc{i}", text)
    bm25.remove("doc1")
    assert bm25.n_docs == 3 and bm25.doc_ids() == ["doc0", "doc2", "doc3"]
    assert bm25.search("knapsack budget", k=5)[0][0] in ("doc0", "doc3") and all(d != "doc1" for d, _ in bm25.search("vector", k=5))
    # sqlite round trip keeps the (possibly native) mirror in sync
    import sqlite3
    conn = sqlite3.connect(tmp_path / "m.db")
    bm25.save(conn, only_dirty=False); index.save(conn, only_dirty=False)
    other = BM25Index(tokenizer=Tokenizer(mode=MODE_CODE)); assert other.load(conn) == 3
    other_vec = Int8VectorIndex(16); assert other_vec.load(conn) == 11
    assert other.search("knapsack budget", k=3)[0][0] == bm25.search("knapsack budget", k=3)[0][0]
    assert [d for d, _ in other_vec.search(vectors[0], k=3)] == [d for d, _ in index.search(vectors[0], k=3)]
    conn.close()


def test_knapsack_rrf_and_fingerprint_dispatch_identically():
    blocks = [Block(block_id=f"b{i}", token_cost=c, utility=float(u), order=i) for i, (c, u) in enumerate([(60, 5), (50, 4), (50, 3), (0, 2), (400, 9)])]
    selection = knapsack_select(blocks, 100)
    assert selection.method == "dp" and selection.total_cost <= 100 and sum(b.utility for b in selection.selected) == 9.0  # 50 + 50 + free
    fused = rrf_fuse({"bm25": ["a", "b", "c"], "vector": ["c", "a"]}, k=60, weights={"bm25": 1.0, "vector": 0.5})
    assert [d for d, _ in fused] == ["a", "c", "b"] and abs(fused[0][1] - (1 / 61 + 0.5 / 62)) < 1e-12
    fp = fingerprint_of([Block(block_id="zone-a:0:x", text="You are careful.", pinned=True)])
    assert len(fp) == 64 and fp != fingerprint_of([Block(block_id="zone-a:0:x", text="You are carefuL.", pinned=True)])


def test_engine_stats_report_the_backend(tmp_path):
    engine = HybridEngine(tmp_path / "m.db")
    try:
        stats = engine.stats()
        assert stats["backend"] == _native.active_backend() and stats["default_mode"] == "bm25"
    finally:
        engine.close()
