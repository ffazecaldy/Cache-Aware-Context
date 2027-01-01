"""Differential parity: Rust core == Python/NumPy for every native function (hypothesis, randomized inputs).

These tests run only when the compiled wheel is installed (``maturin develop --release``); locally without a Rust
toolchain they skip. GitHub Actions builds the wheel and runs them on every push, so a parity regression cannot land.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter

import numpy as np
import pytest

from cache_aware_context import _native

if _native.rust is None:
    pytest.skip("native Rust core not compiled (maturin develop --release); parity suite runs in CI", allow_module_level=True)

pytest.importorskip("hypothesis", reason="audit-only dependency: pip install -e .[audit]")
from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from cache_aware_context.packer.prefix_packer import Block, fingerprint_of, knapsack_select  # noqa: E402
from cache_aware_context.retrieval.bm25 import BM25Index  # noqa: E402
from cache_aware_context.retrieval.hybrid import rrf_fuse  # noqa: E402
from cache_aware_context.retrieval.tokenizer import CODE_KEYWORDS, ENGLISH_STOPWORDS, Tokenizer  # noqa: E402
from cache_aware_context.retrieval.vector_index import Int8VectorIndex, quantize  # noqa: E402

rust = _native.rust
common = dict(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])

identifier_st = st.lists(st.sampled_from("aZ_09"), min_size=1, max_size=14).map("".join)


def test_backend_is_rust_when_the_wheel_is_present():
    assert _native.active_backend() == "rust" and _native.native_version()


# -- tokenizer -------------------------------------------------------------------------------------------

@settings(**common)
@given(parts=st.lists(identifier_st, min_size=1, max_size=12))
def test_tokenize_code_matches_the_python_tokenizer(parts):
    text = " , ".join(parts) + "\n\tdef x(): pass"
    assert rust.tokenize_code(text) == Tokenizer(mode="code").tokenize(text)


def test_tokenize_code_matches_python_on_stopwords_and_keywords():
    """Identifiers made only of stop/keyword letters never hit these; the lists must still be identical."""
    text = "SELECT as or if and not in is like between exists the and of to self def return class while NULL True False None it its"
    assert rust.tokenize_code(text) == Tokenizer(mode="code").tokenize(text)
    assert rust.tokenize_code(text) == [t for t in text.lower().split() if t not in ENGLISH_STOPWORDS or t in CODE_KEYWORDS]


def test_custom_stopwords_bypass_the_native_tokenizer():
    """A custom / disabled stopword list is a Python-only feature: it must still be honoured with the wheel installed."""
    text = "def readFile(path): return the value"
    plain = Tokenizer(mode="code", stopwords=[]).tokenize(text)
    assert plain == ["def", "readfile", "read", "file", "path", "return", "the", "value"]   # nothing dropped
    custom = Tokenizer(mode="code", stopwords=["path"]).tokenize(text)
    assert "path" not in custom and "return" in custom


# -- BM25 -------------------------------------------------------------------------------------------------

class _WhitespaceTokenizer:
    def terms(self, text: str, *, mode: str | None = None) -> dict[str, int]:
        return Counter(text.split())


@settings(**common)
@given(docs=st.lists(st.lists(st.sampled_from(["a", "b", "c", "d", "e"]), max_size=10), min_size=1, max_size=20),
       query=st.lists(st.sampled_from(["a", "b", "c", "d", "e", "zz"]), max_size=5), idf_mode=st.sampled_from(["lucene", "okapi"]))
def test_bm25_native_matches_python(docs, query, idf_mode):
    native = rust.RustBM25Index(k1=1.5, b=0.75, idf_mode=idf_mode)
    reference = BM25Index(tokenizer=_WhitespaceTokenizer(), idf_mode=idf_mode)
    reference._rust = None  # force the pure-Python path as the reference
    for i, tokens in enumerate(docs):
        native.add(f"d{i:03d}", tokens)
        reference.add(f"d{i:03d}", " ".join(tokens))
    if len(docs) > 2:
        native.remove("d001"); reference.remove("d001")
    ours = native.search(query, k=len(docs))
    expected = reference.search(" ".join(query), k=len(docs))
    assert [d for d, _ in ours] == [d for d, _ in expected]
    assert all(abs(a[1] - b[1]) < 1e-9 for a, b in zip(ours, expected))
    for term in ("a", "c", "zz"):
        assert abs(native.idf(term) - reference.idf(term)) < 1e-12
    assert native.len() == reference.n_docs and abs(native.avgdl() - reference.avgdl) < 1e-12


# -- int8 vector index --------------------------------------------------------------------------------------

@settings(**common)
@given(seed=st.integers(0, 2**31 - 1), n=st.integers(1, 200), dim=st.sampled_from([8, 16, 64, 384]), queries=st.integers(1, 4))
def test_int8_native_matches_numpy(seed, n, dim, queries):
    rng = np.random.default_rng(seed)
    vectors = rng.standard_normal((n, dim)).astype(np.float32)
    ids = [f"d{i:03d}" for i in range(n)]
    native = rust.RustInt8VectorIndex(dim)
    python = Int8VectorIndex(dim)
    python._rust = None  # numpy path as the reference
    codes, scales, norms = quantize(vectors)
    for i, doc_id in enumerate(ids):
        native.add(doc_id, codes[i].tobytes(), float(scales[i]), float(norms[i]))
    python.add(ids, vectors)
    if n > 3:
        native.remove(ids[1]); python.remove(ids[1])
    for qi in range(queries):
        q = vectors[rng.integers(0, n)].astype(np.float32)
        q_codes, q_scales, q_norms = quantize(q.reshape(1, -1))
        ours = native.search(q_codes[0].tobytes(), float(q_scales[0]), float(q_norms[0]), n)
        expected = python.search(q, k=n)
        assert [d for d, _ in ours] == [d for d, _ in expected]
        assert all(abs(a[1] - b[1]) < 1e-9 for a, b in zip(ours, expected))


# -- knapsack ---------------------------------------------------------------------------------------------

blocks_st = st.lists(st.builds(Block, block_id=st.just("x"), token_cost=st.one_of(st.just(0), st.integers(1, 300)),
                               utility=st.one_of(st.sampled_from([1.0, 2.0, 3.0]), st.floats(0.0, 10.0)), order=st.just(0)), min_size=1, max_size=12)


@settings(**common)
@given(data=blocks_st, budget=st.integers(0, 1200))
def test_knapsack_native_matches_the_python_dp(data, budget):
    blocks = [Block(block_id=f"b{i}", token_cost=b.token_cost, utility=b.utility, order=i) for i, b in enumerate(data)]
    native = knapsack_select(blocks, budget)           # dispatches to Rust when the wheel is loaded
    weights = [b.token_cost for b in blocks]
    values = [b.utility for b in blocks]
    indices = rust.knapsack_01(weights, values, max(0, budget))
    assert sum(weights[i] for i in indices) <= max(0, budget)
    # parity with the Python DP on the same instance (quantum 1): identical optimum, identical tie-break
    import cache_aware_context.packer.prefix_packer as module
    python = module._dp_pick(blocks, weights, max(0, budget))
    assert sorted(blocks[i].block_id for i in indices) == sorted(b.block_id for b in python)
    assert abs(sum(values[i] for i in indices) - sum(b.utility for b in python)) < 1e-9


# -- RRF fusion + SHA-256 fingerprint ---------------------------------------------------------------------------

@settings(**common)
@given(a=st.lists(st.sampled_from(["p", "q", "r", "s", "t"]), max_size=8), b=st.lists(st.sampled_from(["p", "q", "r", "s", "t"]), max_size=8),
       k=st.integers(1, 100), wa=st.floats(0.0, 2.0), wb=st.floats(0.0, 2.0))
def test_rrf_native_matches_python(a, b, k, wa, wb):
    weights = {"bm25": wa, "vector": wb}
    ours = rrf_fuse({"bm25": a, "vector": b}, k=k, weights=weights)               # native dispatch
    scores: dict[str, float] = {}
    for name, ranked in {"bm25": a, "vector": b}.items():
        weight = weights[name]
        if weight == 0.0:
            continue
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)
    expected = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    assert [d for d, _ in ours] == [d for d, _ in expected] and all(abs(x[1] - y[1]) < 1e-12 for x, y in zip(ours, expected))


@settings(**common)
@given(parts=st.lists(st.tuples(identifier_st, st.text(max_size=40)), max_size=10))
def test_prefix_sha256_native_matches_hashlib(parts):
    digest = hashlib.sha256()
    for block_id, text in parts:
        digest.update(block_id.encode("utf-8", "surrogatepass")); digest.update(b"\x1f")
        digest.update(text.encode("utf-8", "surrogatepass")); digest.update(b"\x1e")
    assert rust.prefix_sha256(parts) == digest.hexdigest() == fingerprint_of([Block(block_id=b, text=t) for b, t in parts])


def test_native_fallback_switch(monkeypatch):
    monkeypatch.setenv("CACHE_AWARE_NATIVE", "0")
    assert _native._load() is None
    monkeypatch.delenv("CACHE_AWARE_NATIVE")
    assert _native._load() is rust
