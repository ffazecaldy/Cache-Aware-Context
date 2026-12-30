"""BM25 inverted index: math, ranking, incremental updates, persistence."""

from __future__ import annotations

import math
import sqlite3

import pytest

from cache_aware_context.retrieval.bm25 import B, K1, BM25Index, content_hash

DOCS = {
    "d1": "the quick brown fox jumps over the lazy dog",
    "d2": "the quick brown fox",
    "d3": "lazy dogs sleep all day",
}


@pytest.fixture
def index() -> BM25Index:
    idx = BM25Index()
    for doc_id, text in DOCS.items():
        idx.add(doc_id, text, mode="text")  # text mode: 'the', 'over', 'all' are dropped
    return idx


def test_defaults_are_the_specified_constants():
    assert (K1, B) == (1.5, 0.75) and (BM25Index().k1, BM25Index().b) == (1.5, 0.75)


def test_idf_formula(index):
    # "fox" is in 2 of 3 documents: ln(1 + (3 - 2 + 0.5) / (2 + 0.5)) = ln(1.6)
    assert index.idf("fox") == pytest.approx(math.log(1.6))
    assert index.idf("missing") == pytest.approx(math.log(1 + 3.5 / 0.5))
    assert BM25Index().idf("anything") == 0.0


def test_term_score_matches_hand_computation(index):
    # documents in text mode (only 'the' is dropped here): d1 = 7 terms, d2 = 3, d3 = 5 -> avgdl = 5
    assert index.total_length == 15 and index.avgdl == pytest.approx(5.0)
    expected = math.log(1.6) * 1 * 2.5 / (1 + 1.5 * (1 - 0.75 + 0.75 * 3 / 5))
    assert index.score_document("d2", 1, "fox") == pytest.approx(expected)


def test_search_ranks_shorter_document_first_for_same_tf(index):
    assert [d for d, _ in index.search("fox", 5)] == ["d2", "d1"]
    assert [d for d, _ in index.search("lazy", 5)] == ["d3", "d1"]


def test_query_term_multiplicity_scales_scores_not_order(index):
    once, twice = index.search("fox", 5), index.search("fox fox", 5)
    assert [d for d, _ in once] == [d for d, _ in twice]
    assert twice[0][1] == pytest.approx(2 * once[0][1])


def test_ties_break_by_doc_id():
    idx = BM25Index()
    idx.add("b", "same text here")
    idx.add("a", "same text here")
    assert [d for d, _ in idx.search("same", 5)] == ["a", "b"]


def test_incremental_add_update_remove():
    idx = BM25Index()
    assert idx.add("a", "alpha beta") is True
    assert idx.add("b", "beta gamma") is True
    assert idx.n_docs == 2 and idx.total_length == 4
    assert idx.add("a", "alpha beta") is False  # unchanged -> no-op
    assert idx.add("a", "alpha delta epsilon") is True  # update
    assert "a" not in idx._postings.get("beta", {}) and "beta" in idx._postings  # d2 still has beta
    assert set(idx._postings["alpha"]) == {"a"} and "epsilon" in idx._postings
    assert idx.n_docs == 2 and idx.total_length == 5 and idx.doc_ids() == ["a", "b"]
    assert idx.remove("b") is True and idx.remove("b") is False
    assert "gamma" not in idx._postings and idx.n_docs == 1
    assert idx.dirty == {"a", "b"}


def test_meta_change_triggers_reindex():
    idx = BM25Index()
    idx.add("a", "x", meta={"v": 1})
    assert idx.add("a", "x", meta={"v": 2}) is True and idx._doc_meta["a"] == {"v": 2}


def test_empty_index_and_k_bounds(index):
    assert BM25Index().search("anything") == []
    assert index.search("fox", 0) == [] and index.search("", 3) == []
    assert len(index.search("the quick brown fox lazy dogs sleep day", 100)) == 3


def test_persistence_roundtrip(tmp_path):
    idx = BM25Index()
    for doc_id, text in DOCS.items():
        idx.add(doc_id, text, mode="text", meta={"path": doc_id})
    conn = sqlite3.connect(tmp_path / "bm.db")
    written = idx.save(conn)
    assert written == 3 and idx.dirty == set()
    assert idx.save(conn) == 0  # nothing dirty
    loaded = BM25Index()
    assert loaded.load(conn) == 3
    assert loaded.search("fox", 5) == idx.search("fox", 5)
    assert loaded._doc_meta["d1"] == {"path": "d1"} and loaded._doc_hash["d1"] == content_hash(DOCS["d1"])
    loaded.remove("d1")
    loaded.save(conn)
    again = BM25Index()
    again.load(conn)
    assert again.doc_ids() == ["d2", "d3"] and "quick" not in again._postings or set(again._postings["quick"]) == {"d2"}
    conn.close()


def test_load_from_empty_db_is_safe(tmp_path):
    conn = sqlite3.connect(tmp_path / "empty.db")
    assert BM25Index().load(conn) == 0
    conn.close()
