"""Embedders: deterministic hashed n-grams; OpenAI-compatible client (mocked HTTP)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

import numpy as np
import pytest

from cache_aware_context.retrieval.embedder import (
    Embedder, EmbeddingError, HashedNgramEmbedder, OpenAICompatibleEmbedder, cosine, embedder_from_env,
)


def test_hashed_embedder_shape_normalised_and_deterministic():
    texts = ["read the file from disk", "write config yaml", "", "   "]
    a, b = HashedNgramEmbedder(384), HashedNgramEmbedder(384)
    matrix_a, matrix_b = a.embed(texts), b.embed(texts)
    assert matrix_a.shape == (4, 384) and matrix_a.dtype == np.float32
    assert np.array_equal(matrix_a, matrix_b)  # stable across instances (crc32, not hash())
    assert np.allclose(np.linalg.norm(matrix_a, axis=1), [1, 1, 0, 0], atol=1e-6)
    assert a.dim == 384 and a.name == "hashed-ngram"


def test_similar_texts_are_closer_than_disjoint_ones():
    embedder = HashedNgramEmbedder(512)
    matrix = embedder.embed(["retrieve cached tokens from the prompt cache", "retrieve cached tokens from the cache",
                             "knapsack packing under a token budget"])
    assert cosine(matrix[0], matrix[1]) > 0.8 > cosine(matrix[0], matrix[2])


def test_identical_texts_embed_identically_and_order_is_kept():
    embedder = HashedNgramEmbedder(64)
    matrix = embedder.embed(["b", "a", "b"])
    assert np.array_equal(matrix[0], matrix[2]) and not np.array_equal(matrix[0], matrix[1])
    assert embedder.embed([]).shape == (0, 64)


def test_feature_cache_is_consistent():
    embedder = HashedNgramEmbedder(32)
    first = embedder._feature("some key")
    assert embedder._feature("some key") == first and 0 <= first[0] < 32 and first[1] in (-1.0, 1.0)
    assert "some key" in embedder._cache


def test_options_and_validation():
    unigrams_only = HashedNgramEmbedder(64, unigrams=True, bigrams=False)
    bigrams_only = HashedNgramEmbedder(64, unigrams=False, bigrams=True)
    text = "alpha beta gamma"
    assert not np.array_equal(unigrams_only.embed([text])[0], bigrams_only.embed([text])[0])
    with pytest.raises(ValueError):
        HashedNgramEmbedder(64, unigrams=False, bigrams=False)
    with pytest.raises(ValueError):
        HashedNgramEmbedder(0)


def test_embedder_is_a_runtime_checkable_protocol():
    assert isinstance(HashedNgramEmbedder(8), Embedder)
    assert not isinstance(object(), Embedder)


class _Response:
    def __init__(self, body):
        self._body = json.dumps(body).encode("utf-8")

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _install_fake_server(monkeypatch, *, shuffle=True, fail_with=None):
    calls: list[dict] = []

    def fake_urlopen(request, timeout=None):
        payload = json.loads(request.data.decode("utf-8"))
        calls.append({"payload": payload, "auth": request.get_header("Authorization"), "url": request.full_url})
        if fail_with is not None:
            raise fail_with
        items = [{"index": i, "embedding": [float(i), 1.0, 0.0]} for i in range(len(payload["input"]))]
        if shuffle:
            items.reverse()
        return _Response({"data": items})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return calls


def test_openai_embedder_reorders_by_index_normalises_and_sends_bearer(monkeypatch):
    calls = _install_fake_server(monkeypatch)
    embedder = OpenAICompatibleEmbedder("http://localhost:11434/v1", "nomic-embed-text", api_key="secret")
    matrix = embedder.embed(["a", "b", "c"])
    assert embedder.url == "http://localhost:11434/v1/embeddings" and embedder.dim == 3
    assert calls[0]["auth"] == "Bearer secret" and calls[0]["payload"] == {"model": "nomic-embed-text", "input": ["a", "b", "c"]}
    assert matrix.shape == (3, 3) and matrix[0].tolist() == [0.0, 1.0, 0.0]  # index 0 restored to row 0
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0)


def test_openai_embedder_url_variants_and_batches(monkeypatch):
    calls = _install_fake_server(monkeypatch, shuffle=False)
    assert OpenAICompatibleEmbedder("http://h:1234", "m").url == "http://h:1234/v1/embeddings"
    assert OpenAICompatibleEmbedder("http://h:1234/v1/", "m").url == "http://h:1234/v1/embeddings"
    embedder = OpenAICompatibleEmbedder("http://h:1234/v1/embeddings", "m", batch_size=2)
    assert embedder.url == "http://h:1234/v1/embeddings"
    assert embedder.embed(["a", "b", "c", "d", "e"]).shape == (5, 3)
    assert [len(c["payload"]["input"]) for c in calls] == [2, 2, 1]
    assert calls[0]["auth"] is None  # local servers need no key
    assert embedder.embed([]).shape == (0, 3)


def test_openai_embedder_errors(monkeypatch):
    _install_fake_server(monkeypatch, fail_with=urllib.error.HTTPError("http://h/v1/embeddings", 500, "boom", {}, None))
    with pytest.raises(EmbeddingError, match="HTTP 500"):
        OpenAICompatibleEmbedder("http://h", "m").embed(["a"])
    _install_fake_server(monkeypatch, fail_with=urllib.error.URLError("refused"))
    with pytest.raises(EmbeddingError, match="unreachable"):
        OpenAICompatibleEmbedder("http://h", "m").embed(["a"])
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _Response({"data": [{"index": 0, "embedding": [1.0]}]}))
    with pytest.raises(EmbeddingError, match="wrong length"):
        OpenAICompatibleEmbedder("http://h", "m").embed(["a", "b"])
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _Response({"data": [{"index": 0, "embedding": [1.0]}, {"index": 1, "embedding": [1.0, 2.0]}]}))
    with pytest.raises(EmbeddingError, match="inconsistent"):
        OpenAICompatibleEmbedder("http://h", "m").embed(["a", "b"])
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _Response({"data": [{"index": 0, "embedding": [1.0, 2.0]}, {"index": 0, "embedding": [1.0, 2.0]}]}))
    with pytest.raises(EmbeddingError, match="missing index"):
        OpenAICompatibleEmbedder("http://h", "m").embed(["a", "b"])
    with pytest.raises(EmbeddingError):
        OpenAICompatibleEmbedder("http://h", "m").dim  # unknown until the first call


def test_embedder_from_env(monkeypatch):
    monkeypatch.delenv("CACHE_AWARE_EMBED_URL", raising=False)
    assert isinstance(embedder_from_env(), HashedNgramEmbedder)
    monkeypatch.setenv("CACHE_AWARE_EMBED_URL", "http://localhost:11434")
    assert isinstance(embedder_from_env(), HashedNgramEmbedder)  # model missing -> fallback
    monkeypatch.setenv("CACHE_AWARE_EMBED_MODEL", "nomic-embed-text")
    monkeypatch.setenv("CACHE_AWARE_EMBED_DIM", "768")
    picked = embedder_from_env()
    assert isinstance(picked, OpenAICompatibleEmbedder) and picked.dim == 768 and picked.model == "nomic-embed-text"


def test_cosine_helper():
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0) and cosine([1, 0], [0, 1]) == 0.0 and cosine([0, 0], [1, 1]) == 0.0
