"""Pluggable embedding interface with two zero-dependency implementations.

- ``HashedNgramEmbedder``: deterministic feature hashing of uni-grams + bi-grams (``crc32``-based,
  stable across processes) into an L2-normalised ``float32`` vector (default dim 384). Offline tests,
  CI and a zero-API local fallback.
- ``OpenAICompatibleEmbedder``: stdlib ``urllib.request`` client for any OpenAI-compatible
  ``/v1/embeddings`` endpoint (Ollama, LM Studio, vLLM, OpenAI, …). No ``openai`` SDK.

Both return ``[n, dim] float32`` L2-normalised rows, as the hybrid engine's cosine search expects.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
import zlib
from collections import Counter
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .tokenizer import Tokenizer


class EmbeddingError(RuntimeError):
    """Raised by a remote embedder on transport / HTTP / payload errors."""


@runtime_checkable
class Embedder(Protocol):
    """Everything the hybrid engine needs from an embedding backend."""

    name: str

    @property
    def dim(self) -> int: ...

    def embed(self, texts: list[str]) -> np.ndarray:
        """``[len(texts), dim]`` float32, L2-normalised (zero rows for empty/blank texts)."""
        ...


def _normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1)
    norms[norms == 0] = 1.0
    return matrix / norms[:, None].astype(np.float32)


class HashedNgramEmbedder:
    """Deterministic local feature-hashing embedder (no model, no network).

    Each token / bigram hashes to one dimension with a sign bit; weights are sub-linear term
    frequencies (``1 + ln(tf)``). The per-token (index, sign) cache makes large batches cheap.
    """

    name = "hashed-ngram"

    def __init__(self, dim: int = 384, *, tokenizer: Tokenizer | None = None, unigrams: bool = True, bigrams: bool = True):
        if dim <= 0:
            raise ValueError("dim must be positive")
        if not (unigrams or bigrams):
            raise ValueError("enable unigrams or bigrams")
        self._dim = int(dim)
        self.tokenizer = tokenizer or Tokenizer()
        self.unigrams, self.bigrams = unigrams, bigrams
        self._cache: dict[str, tuple[int, float]] = {}

    @property
    def dim(self) -> int:
        return self._dim

    def _feature(self, key: str) -> tuple[int, float]:
        hit = self._cache.get(key)
        if hit is None:
            digest = zlib.crc32(key.encode("utf-8"))  # stable across processes (unlike hash())
            hit = (digest % self._dim, 1.0 if not (digest >> 31) & 1 else -1.0)
            self._cache[key] = hit
        return hit

    def _weighted_keys(self, text: str) -> Counter:
        tokens = self.tokenizer.tokenize(text)
        keys: list[str] = []
        if self.unigrams:
            keys.extend(tokens)
        if self.bigrams:
            keys.extend(f"{a} {b}" for a, b in zip(tokens, tokens[1:]))
        return Counter(keys)

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            weighted = self._weighted_keys(text)
            if not weighted:
                continue
            indices = np.fromiter((self._feature(k)[0] for k in weighted), dtype=np.int64, count=len(weighted))
            signs = np.fromiter((self._feature(k)[1] for k in weighted), dtype=np.float32, count=len(weighted))
            weights = np.fromiter((1.0 + np.log(c) for c in weighted.values()), dtype=np.float32, count=len(weighted))
            out[row] = np.bincount(indices, weights=signs * weights, minlength=self._dim)
        return _normalize(out)


class OpenAICompatibleEmbedder:
    """``POST {base_url}/embeddings`` with ``{"model", "input": [...]}``; no SDK.

    ``base_url`` may already end with ``/v1`` or with ``/embeddings``. ``api_key`` is sent as a
    bearer token when given (local servers such as Ollama usually need none). Responses are mapped
    back to request order by their ``index`` field.
    """

    name = "openai-compatible"

    def __init__(self, base_url: str, model: str, *, api_key: str | None = None, timeout: float = 60.0, batch_size: int = 64, dim: int | None = None):
        base = base_url.rstrip("/")
        if base.endswith("/embeddings"):
            self.url = base
        elif base.endswith("/v1"):
            self.url = base + "/embeddings"
        else:
            self.url = base + "/v1/embeddings"
        self.model = model
        self.api_key = api_key
        self.timeout = float(timeout)
        self.batch_size = max(1, int(batch_size))
        self._dim = dim

    @property
    def dim(self) -> int:
        if self._dim is None:
            raise EmbeddingError("dimension unknown until the first embed() call")
        return self._dim

    def _request(self, batch: list[str]) -> list[list[float]]:
        payload = json.dumps({"model": self.model, "input": batch}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(self.url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:  # noqa: S310 - fixed http(s) endpoint supplied by the operator
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise EmbeddingError(f"{self.url} returned HTTP {exc.code}: {exc.reason}") from exc
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise EmbeddingError(f"{self.url} unreachable or invalid: {exc}") from exc
        data = body.get("data") if isinstance(body, dict) else None
        if not isinstance(data, list) or len(data) != len(batch):
            raise EmbeddingError("unexpected embeddings payload: 'data' missing or of the wrong length")
        ordered: list[list[float] | None] = [None] * len(batch)
        for item in data:
            index = int(item.get("index", 0)) if isinstance(item, dict) else -1
            vector = item.get("embedding") if isinstance(item, dict) else None
            if not (0 <= index < len(batch)) or not isinstance(vector, list):
                raise EmbeddingError("unexpected embeddings payload: bad item")
            ordered[index] = vector
        if any(v is None for v in ordered):
            raise EmbeddingError("unexpected embeddings payload: missing index")
        return ordered  # type: ignore[return-value]

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim if self._dim else 1), dtype=np.float32)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._request(list(texts[start:start + self.batch_size])))
        widths = {len(v) for v in vectors}
        if len(widths) != 1:
            raise EmbeddingError(f"inconsistent embedding dimensions: {sorted(widths)}")
        self._dim = widths.pop()
        return _normalize(np.array(vectors, dtype=np.float32))


def embedder_from_env(default: Embedder | None = None) -> Embedder:
    """Pick an embedder from the environment (used by the Hermes memory provider).

    ``CACHE_AWARE_EMBED_URL`` + ``CACHE_AWARE_EMBED_MODEL`` (optionally ``CACHE_AWARE_EMBED_KEY``,
    ``CACHE_AWARE_EMBED_DIM``) select ``OpenAICompatibleEmbedder``; otherwise the hashed fallback.
    """
    url, model = os.environ.get("CACHE_AWARE_EMBED_URL", "").strip(), os.environ.get("CACHE_AWARE_EMBED_MODEL", "").strip()
    if url and model:
        dim = os.environ.get("CACHE_AWARE_EMBED_DIM", "").strip()
        return OpenAICompatibleEmbedder(url, model, api_key=os.environ.get("CACHE_AWARE_EMBED_KEY") or None,
                                        dim=int(dim) if dim.isdigit() else None)
    return default or HashedNgramEmbedder()


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine between two 1-D vectors (helper for tests and diagnostics)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / denom if denom else 0.0


def format_texts(texts: Sequence[str], limit: int = 200) -> list[str]:
    """Debug helper: truncate texts for logging."""
    return [t if len(t) <= limit else t[:limit] + "…" for t in texts]


def describe(embedder: Any) -> dict[str, Any]:
    return {"name": getattr(embedder, "name", type(embedder).__name__), "dim": getattr(embedder, "dim", None)}
