"""Hybrid engine: RRF math, recency decay, add/search/dedupe/remove, SQLite persistence, modes."""

from __future__ import annotations

import json
import sqlite3

import pytest

from cache_aware_context.retrieval.chunker import Chunker, content_hash
from cache_aware_context.retrieval.embedder import HashedNgramEmbedder
from cache_aware_context.retrieval.hybrid import (
    AddResult, HybridEngine, SearchHit, format_hits, hits_to_json, recency_decay, recommended_mode, rrf_fuse,
)

TEXTS = {
    "a": "The knapsack packer chooses context blocks under the token budget with a 0/1 knapsack.",
    "b": "SQLite uses a write-ahead log so readers never block writers during indexing.",
    "c": "Prompt caching keeps the immutable prefix warm and only rewrites the dynamic suffix.",
    "d": "The knapsack packer chooses context blocks under the token budget with a 0/1 knapsack.",  # duplicate of a
}


def _engine(tmp_path, **kwargs) -> HybridEngine:
    return HybridEngine(tmp_path / "memory.db", embedder=HashedNgramEmbedder(128), **kwargs)


# -- pure functions -----------------------------------------------------------------------------

def test_rrf_fuse_math_and_order():
    fused = rrf_fuse({"a": ["x", "y"], "b": ["y", "z"]})
    assert fused[0][0] == "y" and fused[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[1] == ("x", pytest.approx(1 / 61)) and fused[2] == ("z", pytest.approx(1 / 62))


def test_rrf_fuse_custom_k_and_weights():
    assert rrf_fuse({"a": ["x"]}, k=10)[0][1] == pytest.approx(1 / 11)
    assert rrf_fuse({"a": ["x"], "b": ["y"]}, weights={"a": 2.0, "b": 1.0})[0] == ("x", pytest.approx(2 / 61))
    assert rrf_fuse({"a": ["x"], "b": ["y"]}, weights={"b": 0.0}) == [("x", pytest.approx(1 / 61))]
    assert rrf_fuse({}) == []


def test_rrf_fuse_breaks_ties_by_doc_id():
    assert rrf_fuse({"a": ["z"], "b": ["y"]}) == [("y", pytest.approx(1 / 61)), ("z", pytest.approx(1 / 61))]


def test_recency_decay():
    assert recency_decay(0, 10) == 1.0 and recency_decay(10, 10) == pytest.approx(0.5) and recency_decay(20, 10) == pytest.approx(0.25)
    assert recency_decay(-5, 10) == 1.0
    with pytest.raises(ValueError):
        recency_decay(1, 0)


# -- engine ---------------------------------------------------------------------------------------

def test_add_dedupe_and_search(tmp_path):
    with _engine(tmp_path) as engine:
        result = engine.add_chunks(Chunker().chunk_text(TEXTS["a"], path="a.md") + Chunker().chunk_text(TEXTS["d"], path="d.md")
                                   + Chunker().chunk_text(TEXTS["b"], path="b.md"))
        assert isinstance(result, AddResult) and result.added == 2 and result.duplicates == 1 and result.removed == 0
        assert len(result.doc_ids) == 2
        stats = engine.stats()
        assert stats["chunks"] == stats["bm25_docs"] == stats["vectors"] == 2 and stats["embedder"] == "hashed-ngram"
        assert engine.default_mode == "bm25" and engine.search("knapsack budget blocks", 5)[0].ranks == {"bm25": 1}  # hashed embedder -> bm25
        hits = engine.search("knapsack budget blocks", 5, mode="hybrid")
        assert hits[0].chunk.path == "a.md" and hits[0].ranks == {"bm25": 1, "vector": 1}
        assert hits[0].recency_factor is None and isinstance(hits[0], SearchHit)
        assert all(h.chunk.path != "d.md" for h in hits)  # duplicate content never indexed
        again = engine.add_text(TEXTS["a"], path="again.md")
        assert again == []  # duplicate content skipped across paths


def test_search_modes(tmp_path):
    with _engine(tmp_path) as engine:
        engine.add_text("zephyr quixotic jamboree", path="lex.md")
        engine.add_text("write-ahead log readers writers", path="wal.md")
        assert engine.search("zephyr quixotic", 3, mode="bm25")[0].chunk.path == "lex.md"
        assert engine.search("zephyr quixotic", 3, mode="vector")[0].chunk.path == "lex.md"
        assert engine.search("zephyr quixotic", 1, mode="vector") == engine.search("zephyr quixotic", 1, mode="vector")
        hybrid = engine.search("zephyr quixotic", 3, mode="hybrid")
        assert hybrid[0].ranks == {"bm25": 1, "vector": 1}
        assert recommended_mode(HashedNgramEmbedder()) == "bm25" and recommended_mode(type("Neural", (), {"name": "nomic-embed-text"})()) == "hybrid"
        with pytest.raises(ValueError):
            engine.search("x", mode="fuzzy")
        assert engine.search("   ", 3) == [] and engine.search("x", 0) == []


def test_remove_path_and_reindex_replaces_stale_chunks(tmp_path):
    with _engine(tmp_path) as engine:
        engine.add_text(TEXTS["a"], path="notes/a.md")
        old_ids = list(engine._chunks)
        engine.add_text(TEXTS["a"] + " Updated with newer details about the budget.", path="notes/a.md")
        assert set(engine._chunks).isdisjoint(old_ids) and engine.stats()["chunks"] == 1
        assert engine.remove_path("notes/a.md") == 1 and engine.stats()["chunks"] == 0
        assert engine.remove_path("missing") == 0
        assert engine.search("knapsack", 3) == []


def test_persistence_reload_gives_identical_results(tmp_path):
    db = tmp_path / "memory.db"
    with _engine(tmp_path) as engine:
        for key in ("a", "b", "c"):
            engine.add_text(TEXTS[key], path=f"{key}.md")
        before = engine.search("prompt caching immutable prefix", 5)
    reloaded = _engine(tmp_path)
    assert reloaded.stats()["chunks"] == 3
    after = reloaded.search("prompt caching immutable prefix", 5)
    assert [(h.doc_id, round(h.score, 9)) for h in after] == [(h.doc_id, round(h.score, 9)) for h in before]
    assert after[0].chunk.path == "c.md"
    with pytest.raises(RuntimeError):
        HybridEngine(db, read_only=True, embedder=HashedNgramEmbedder(128)).add_text("x", path="y")
    with pytest.raises(FileNotFoundError):
        HybridEngine(tmp_path / "missing.db", read_only=True, embedder=HashedNgramEmbedder(128))
    reloaded.close()


def test_recency_decay_in_search(tmp_path):
    with _engine(tmp_path, recency_half_life=100.0) as engine:
        engine.add_text("identical scoring text about caching", path="old.md")
        engine.add_text("identical scoring text about caching!", path="new.md")
        for doc_id, chunk in engine._chunks.items():
            engine._chunks[doc_id] = type(chunk)(**{**chunk.as_dict(), "updated_at": chunk.updated_at - 1000.0 if chunk.path == "old.md" else chunk.updated_at})
        hits = engine.search("identical scoring text caching", 5)
        assert hits[0].chunk.path == "new.md" and hits[0].recency_factor == pytest.approx(1.0, abs=1e-3) and 0.0 < hits[1].recency_factor < 0.01


def test_index_path_file_and_directory(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "mod.py").write_text("import os\n\ndef f():\n    return 'sqlite wal readers'\n", encoding="utf-8")
    (tmp_path / "src" / "readme.md").write_text("# Readme\n\n" + "knapsack budget " * 20 + "\n", encoding="utf-8")
    (tmp_path / "src" / "img.png").write_bytes(b"\x89PNG")
    with _engine(tmp_path) as engine:
        result = engine.index_path(tmp_path / "src")
        assert result.added >= 2 and {c.path for c in engine._chunks.values()} == {"mod.py", "readme.md"}
        single = engine.index_path(tmp_path / "src" / "mod.py")
        assert single.added == 0 and single.duplicates >= 1  # unchanged file
        assert engine.search("sqlite wal readers", 2)[0].chunk.path == "mod.py"
        with pytest.raises(FileNotFoundError):
            engine.index_path(tmp_path / "nope")


def test_formatting_helpers(tmp_path):
    with _engine(tmp_path) as engine:
        engine.add_text(TEXTS["a"], path="a.md")
        hits = engine.search("knapsack", 1, mode="hybrid")
        text = format_hits(hits)
        assert "a.md:1-" in text and "bm25#1" in text and "vector#1" in text
        payload = json.loads(hits_to_json(hits))
        assert payload[0]["path"] == "a.md" and payload[0]["ranks"] == {"bm25": 1, "vector": 1}
        assert format_hits([]) == "" and json.loads(hits_to_json([])) == []


def test_engine_rejects_mismatched_embedding_dim_on_reload(tmp_path):
    with _engine(tmp_path) as engine:
        engine.add_text(TEXTS["a"], path="a.md")
    with pytest.raises(Exception):
        HybridEngine(tmp_path / "memory.db", embedder=HashedNgramEmbedder(64)).close()  # 64-dim index vs 128-dim rows
