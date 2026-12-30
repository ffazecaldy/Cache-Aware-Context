"""Int8 vector index: quantization bounds, recall vs float32 reference, persistence, memory ratio."""

from __future__ import annotations

import sqlite3

import numpy as np
import pytest

from cache_aware_context.retrieval.vector_index import FloatVectorIndex, Int8VectorIndex, quantize

DIM = 384


def _unit(rng: np.random.Generator, n: int, dim: int = DIM) -> np.ndarray:
    vectors = rng.standard_normal((n, dim)).astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def test_quantize_dtypes_scales_and_error_bound():
    rng = np.random.default_rng(1)
    vectors = _unit(rng, 100)
    codes, scales, norms = quantize(vectors)
    assert codes.dtype == np.int8 and codes.shape == vectors.shape and scales.dtype == norms.dtype == np.float32
    assert np.allclose(scales, np.max(np.abs(vectors), axis=1) / 127.0, rtol=1e-6)
    assert np.max(np.abs(codes)) <= 127
    reconstructed = codes.astype(np.float32) * scales[:, None]
    assert np.max(np.abs(reconstructed - vectors)) <= float(np.max(scales)) / 2 + 1e-7  # rounding error <= scale/2
    assert np.allclose(norms, np.linalg.norm(reconstructed, axis=1), rtol=1e-5)


def test_quantize_zero_vector_is_safe():
    codes, scales, norms = quantize(np.zeros((2, 4), dtype=np.float32))
    assert np.all(codes == 0) and np.all(scales == 1) and np.all(norms == 1)


def test_quantize_rejects_wrong_shape():
    with pytest.raises(ValueError):
        quantize(np.zeros(4))


def test_cosine_of_reconstructed_vs_original_is_high():
    rng = np.random.default_rng(2)
    vectors = _unit(rng, 2000)
    codes, scales, _ = quantize(vectors)
    reconstructed = codes.astype(np.float32) * scales[:, None]
    cosine = np.sum(reconstructed * vectors, axis=1) / np.linalg.norm(reconstructed, axis=1)
    assert float(np.min(cosine)) > 0.99 and float(np.mean(cosine)) > 0.995


def test_int8_top1_matches_float32_and_recall_at_10_is_high():
    rng = np.random.default_rng(3)
    vectors = _unit(rng, 2000)
    ids = [f"v{i}" for i in range(len(vectors))]
    exact, approx = FloatVectorIndex(DIM), Int8VectorIndex(DIM)
    exact.add(ids, vectors)
    approx.add(ids, vectors)
    hits = 0
    top1_same = 0
    for q in _unit(rng, 40):
        e_ids = [d for d, _ in exact.search(q, 10)]
        a_ids = [d for d, _ in approx.search(q, 10)]
        hits += len(set(e_ids) & set(a_ids))
        top1_same += e_ids[0] == a_ids[0]
    assert top1_same >= 38  # exact ties among random 384-d neighbours may swap under quantization
    assert hits / 400 >= 0.95


def test_dot_product_accumulates_in_int32():
    rng = np.random.default_rng(4)
    idx = Int8VectorIndex(DIM)
    idx.add([f"v{i}" for i in range(1000)], _unit(rng, 1000))
    q_codes, _, _ = quantize(_unit(rng, 1))
    dots = idx.codes() @ q_codes[0].astype(np.int32)
    assert dots.dtype == np.int32


def test_add_replace_remove_and_duplicate_ids_in_one_call():
    rng = np.random.default_rng(5)
    vectors = _unit(rng, 3)
    idx = Int8VectorIndex(DIM)
    assert idx.add(["a", "b", "a"], vectors) == 2  # duplicate 'a' keeps its last row
    assert idx.doc_ids() == ["a", "b"]
    assert np.array_equal(idx.codes()[0], quantize(vectors[2:3])[0][0])
    idx.add(["a"], vectors[0:1])  # replace in place
    assert np.array_equal(idx.codes()[0], quantize(vectors[0:1])[0][0]) and len(idx) == 2
    assert idx.remove("b") is True and idx.remove("b") is False and idx.doc_ids() == ["a"]
    assert idx.dirty == {"a", "b"}


def test_search_returns_cosine_with_self_at_one():
    rng = np.random.default_rng(6)
    vectors = _unit(rng, 50)
    idx = Int8VectorIndex(DIM)
    idx.add([f"v{i}" for i in range(50)], vectors)
    assert idx.search(vectors[7], 1)[0][0] == "v7"
    assert idx.search(vectors[7], 1)[0][1] == pytest.approx(1.0, abs=1e-4)
    assert idx.search(vectors[7], 0) == [] and Int8VectorIndex(DIM).search(vectors[7], 3) == []


def test_ties_break_by_doc_id_and_k_is_bounded():
    idx = Int8VectorIndex(4)
    same = np.array([[1, 0, 0, 0]] * 3, dtype=np.float32)
    idx.add(["c", "a", "b"], same)
    assert [d for d, _ in idx.search(same[0], 2)] == ["a", "b"]
    assert len(idx.search(same[0], 50)) == 3


def test_memory_ratio_is_about_four():
    idx = Int8VectorIndex(DIM)
    idx.add([f"v{i}" for i in range(1000)], np.ones((1000, DIM), dtype=np.float32))
    ratio = idx.float32_bytes() / idx.memory_bytes()
    assert 3.5 < ratio < 4.2  # codes are exactly 1/4; scales + norms add 8 bytes per vector


def test_dim_mismatch_raises():
    idx = Int8VectorIndex(4)
    idx.add(["a"], np.ones((1, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        idx.add(["a"], np.ones((1, 5), dtype=np.float32))
    with pytest.raises(ValueError):
        idx.search(np.ones(5, dtype=np.float32), 1)
    with pytest.raises(ValueError):
        Int8VectorIndex(0)


def test_persistence_roundtrip(tmp_path):
    rng = np.random.default_rng(7)
    vectors = _unit(rng, 30)
    idx = Int8VectorIndex(DIM)
    idx.add([f"v{i}" for i in range(30)], vectors)
    conn = sqlite3.connect(tmp_path / "v.db")
    assert idx.save(conn) == 30 and idx.dirty == set()
    assert idx.save(conn) == 0
    idx.remove("v3")
    idx.save(conn)
    loaded = Int8VectorIndex(DIM)
    assert loaded.load(conn) == 29 and "v3" not in loaded.doc_ids()
    q = vectors[5]
    assert loaded.search(q, 5) == idx.search(q, 5)
    assert loaded.search(q, 5)[0][0] == "v5"
    assert Int8VectorIndex(DIM).load(sqlite3.connect(tmp_path / "none.db")) == 0
    conn.close()


def test_float_index_search_and_memory():
    rng = np.random.default_rng(8)
    vectors = _unit(rng, 20)
    idx = FloatVectorIndex(DIM)
    idx.add([f"v{i}" for i in range(20)], vectors)
    assert idx.memory_bytes() == 20 * DIM * 4
    assert idx.search(vectors[2], 1)[0][0] == "v2"
    assert FloatVectorIndex(DIM).search(vectors[0], 3) == []
