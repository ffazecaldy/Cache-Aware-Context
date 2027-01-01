"""Int8 symmetric scalar-quantized vector index (NumPy) with an exact float32 reference.

Quantization (per vector): ``scale = max(|v|) / 127``, ``code = round(v / scale)`` clipped to
``[-127, 127]`` (``np.int8``). Memory for a 384-d corpus is ~4x smaller than ``float32`` plus two
``float32`` scalars per vector (``scale`` and the de-quantized L2 norm). Search is cosine similarity
between de-quantized vectors: the integer dot product is accumulated in **int32** (``int8 @ int32``
promotes; ``127 * 127 * 384`` cannot overflow), then rescaled — exact integer arithmetic, so the
ranking is deterministic.

Persistence: SQLite rows ``(doc_id, scale, norm, code BLOB)``.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence

import numpy as np

from .. import _native

INT8_MAX = 127
_MATMUL_CHUNK = 8192  # rows per int8->int32 matmul chunk (bounds the temporary numpy allocates)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS vectors (
    doc_id TEXT PRIMARY KEY,
    scale  REAL NOT NULL,
    norm   REAL NOT NULL,
    code   BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS vectors_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def quantize(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(codes int8 [n, d], scales float32 [n], norms float32 [n])`` for a float32 matrix.

    ``norms`` are the L2 norms of the *de-quantized* vectors (needed for exact cosine of the
    reconstructed vectors). All-zero vectors get scale 1 and norm 1 (search returns 0 for them).
    """
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    if vectors.ndim != 2:
        raise ValueError(f"expected a 2-D array, got shape {vectors.shape}")
    max_abs = np.max(np.abs(vectors), axis=1)
    scales = (max_abs / float(INT8_MAX)).astype(np.float32)
    scales[scales == 0] = np.float32(1.0)
    codes = np.clip(np.rint(vectors / scales[:, None]), -INT8_MAX, INT8_MAX).astype(np.int8)
    dequantized = codes.astype(np.float32) * scales[:, None]
    norms = np.linalg.norm(dequantized, axis=1).astype(np.float32)
    norms[norms == 0] = np.float32(1.0)
    return codes, scales, norms


def _top_k(scores: np.ndarray, id_rank: np.ndarray | None, ids: list[str], k: int) -> list[tuple[str, float]]:
    """Deterministic top-k: by descending score, ties by ascending doc_id (``id_rank`` = id order rank)."""
    n = len(ids)
    k = min(max(k, 0), n)
    if k == 0:
        return []
    if id_rank is None:
        id_rank = np.arange(n)
    # lexsort: last key is primary -> descending score, then ascending id rank. Ties are exact.
    order = np.lexsort((id_rank, -scores))[:k]
    return [(ids[i], float(scores[i])) for i in order]


def _compute_id_rank(ids: list[str]) -> np.ndarray:
    """Rank of each position in ``ids`` when the ids are sorted (the deterministic tie-break key)."""
    order = sorted(range(len(ids)), key=lambda i: ids[i])
    ranks = np.empty(len(ids), dtype=np.int64)
    for rank, index in enumerate(order):
        ranks[index] = rank
    return ranks


def _last_occurrences(ids: Sequence[str]) -> list[tuple[str, int]]:
    """``[(doc_id, row)]`` with duplicates collapsed to their last occurrence, in first-seen order."""
    last: dict[str, int] = {}
    for row, doc_id in enumerate(ids):
        last[doc_id] = row
    order: dict[str, int] = {}
    for row, doc_id in enumerate(ids):
        order.setdefault(doc_id, last[doc_id])
    return list(order.items())


class Int8VectorIndex:
    """Approximate (quantized) cosine search over int8 codes with per-vector scales."""

    def __init__(self, dim: int):
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = int(dim)
        self._ids: list[str] = []
        self._pos: dict[str, int] = {}
        self._codes = np.zeros((0, self.dim), dtype=np.int8)
        self._scales = np.zeros(0, dtype=np.float32)
        self._norms = np.zeros(0, dtype=np.float32)
        self._id_rank: np.ndarray | None = np.zeros(0, dtype=np.int64)
        self._dirty: set[str] = set()
        self._rust = _native.new_vector(self.dim)  # compiled mirror (None without the wheel)

    def _rust_push(self, doc_id: str) -> None:
        if self._rust is not None:
            row = self._pos[doc_id]
            self._rust.add(doc_id, self._codes[row].tobytes(), float(self._scales[row]), float(self._norms[row]))

    def _rust_reset(self) -> None:
        self._rust = _native.new_vector(self.dim)
        if self._rust is not None:
            for doc_id in self._ids:
                self._rust_push(doc_id)

    def _id_rank_now(self) -> np.ndarray:
        if self._id_rank is None or len(self._id_rank) != len(self._ids):
            self._id_rank = _compute_id_rank(self._ids)
        return self._id_rank

    # -- stats -------------------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._ids)

    def doc_ids(self) -> list[str]:
        return list(self._ids)

    @property
    def dirty(self) -> set[str]:
        return set(self._dirty)

    def codes(self) -> np.ndarray:
        return self._codes

    def memory_bytes(self) -> int:
        return int(self._codes.nbytes + self._scales.nbytes + self._norms.nbytes)

    def float32_bytes(self) -> int:
        """Size the same corpus would occupy as float32 (for the compression ratio)."""
        return int(len(self._ids) * self.dim * 4)

    def dequantized(self) -> np.ndarray:
        """Reconstructed float32 vectors (tests / reference comparisons)."""
        return self._codes.astype(np.float32) * self._scales[:, None]

    # -- mutation ----------------------------------------------------------------------------

    def add(self, ids: Sequence[str], vectors: np.ndarray) -> int:
        """Insert or replace ``vectors`` (``[n, dim]`` float) under ``ids``. Returns rows written.

        A repeated id inside one call keeps its last row; an existing id is replaced in place.
        """
        vectors = np.asarray(vectors, dtype=np.float32)
        ids = list(ids)
        if vectors.ndim != 2 or vectors.shape != (len(ids), self.dim):
            raise ValueError(f"expected shape ({len(ids)}, {self.dim}), got {vectors.shape}")
        codes, scales, norms = quantize(vectors)
        occurrences = _last_occurrences(ids)
        fresh: list[tuple[str, int]] = []
        for doc_id, row in occurrences:
            existing = self._pos.get(doc_id)
            if existing is None:
                fresh.append((doc_id, row))
                continue
            self._codes[existing], self._scales[existing], self._norms[existing] = codes[row], scales[row], norms[row]
        if fresh:
            rows = np.fromiter((row for _, row in fresh), dtype=np.int64, count=len(fresh))
            self._codes = np.concatenate([self._codes, codes[rows]])
            self._scales = np.concatenate([self._scales, scales[rows]])
            self._norms = np.concatenate([self._norms, norms[rows]])
            start = len(self._ids)
            for offset, (doc_id, _) in enumerate(fresh):
                self._ids.append(doc_id)
                self._pos[doc_id] = start + offset
            self._id_rank = None  # ids changed: recompute lazily on the next search
        self._dirty.update(doc_id for doc_id, _ in occurrences)
        if self._rust is not None:
            for doc_id, _ in occurrences:
                self._rust_push(doc_id)
        return len(occurrences)

    def remove(self, doc_id: str) -> bool:
        row = self._pos.pop(doc_id, None)
        if row is None:
            return False
        keep = np.arange(len(self._ids)) != row
        self._codes = self._codes[keep]
        self._scales = self._scales[keep]
        self._norms = self._norms[keep]
        del self._ids[row]
        self._pos = {d: i for i, d in enumerate(self._ids)}
        self._id_rank = None
        self._dirty.add(doc_id)
        if self._rust is not None:
            self._rust.remove(doc_id)
        return True

    def clear(self) -> None:
        self._ids.clear(); self._pos.clear(); self._dirty.clear()
        self._codes = np.zeros((0, self.dim), dtype=np.int8)
        self._scales = np.zeros(0, dtype=np.float32)
        self._norms = np.zeros(0, dtype=np.float32)
        self._id_rank = None
        self._rust_reset()

    # -- search ------------------------------------------------------------------------------

    def search(self, query: np.ndarray, k: int = 10) -> list[tuple[str, float]]:
        """Top-k cosine between the de-quantized corpus and the de-quantized ``query``."""
        if k <= 0 or not self._ids:
            return []
        query = np.asarray(query, dtype=np.float32).reshape(-1)
        if query.shape[0] != self.dim:
            raise ValueError(f"query must have dim {self.dim}, got {query.shape[0]}")
        q_codes, q_scales, q_norms = quantize(query.reshape(1, -1))
        if self._rust is not None and self._rust.len() == len(self._ids):  # native path: identical scores/ranking (parity-tested)
            return [(str(doc_id), float(score)) for doc_id, score in
                    self._rust.search(q_codes[0].tobytes(), float(q_scales[0]), float(q_norms[0]), k)]
        q32 = q_codes[0].astype(np.int32)
        n = len(self._ids)
        if n <= _MATMUL_CHUNK:
            dots = self._codes @ q32  # int32 accumulation, no overflow
        else:  # chunked: numpy upcasts the int8 codes to int32 per chunk, so the temporary stays bounded
            dots = np.empty(n, dtype=np.int32)
            for start in range(0, n, _MATMUL_CHUNK):
                dots[start:start + _MATMUL_CHUNK] = self._codes[start:start + _MATMUL_CHUNK] @ q32
        scores = dots.astype(np.float64) * (self._scales.astype(np.float64) * float(q_scales[0])) / (
            self._norms.astype(np.float64) * float(q_norms[0])
        )
        return _top_k(scores, self._id_rank_now(), self._ids, k)

    # -- persistence -------------------------------------------------------------------------

    def save(self, conn: sqlite3.Connection, *, only_dirty: bool = True) -> int:
        conn.executescript(_SCHEMA)
        conn.execute("INSERT OR REPLACE INTO vectors_meta(key, value) VALUES('dim', ?)", (str(self.dim),))
        ids = self._dirty if only_dirty else set(self._ids)
        written = 0
        with conn:
            for doc_id in ids:
                row = self._pos.get(doc_id)
                if row is None:
                    conn.execute("DELETE FROM vectors WHERE doc_id = ?", (doc_id,))
                    continue
                conn.execute(
                    "INSERT OR REPLACE INTO vectors(doc_id, scale, norm, code) VALUES (?, ?, ?, ?)",
                    (doc_id, float(self._scales[row]), float(self._norms[row]), self._codes[row].tobytes()),
                )
                written += 1
        self._dirty.clear()
        return written

    def load(self, conn: sqlite3.Connection) -> int:
        self.clear()
        try:
            rows = conn.execute("SELECT doc_id, scale, norm, code FROM vectors").fetchall()
        except sqlite3.OperationalError:
            return 0
        if not rows:
            return 0
        codes = np.frombuffer(b"".join(row[3] for row in rows), dtype=np.int8).reshape(len(rows), self.dim).copy()
        self._ids = [row[0] for row in rows]
        self._pos = {d: i for i, d in enumerate(self._ids)}
        self._scales = np.array([row[1] for row in rows], dtype=np.float32)
        self._norms = np.array([row[2] for row in rows], dtype=np.float32)
        self._codes = codes
        self._id_rank = None
        self._rust_reset()
        return len(rows)


class FloatVectorIndex:
    """Exact float32 cosine index — the recall ground truth for the int8 index."""

    def __init__(self, dim: int):
        self.dim = int(dim)
        self._ids: list[str] = []
        self._pos: dict[str, int] = {}
        self._matrix = np.zeros((0, self.dim), dtype=np.float32)
        self._id_rank: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self._ids)

    def doc_ids(self) -> list[str]:
        return list(self._ids)

    def memory_bytes(self) -> int:
        return int(self._matrix.nbytes)

    def add(self, ids: Sequence[str], vectors: np.ndarray) -> int:
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        ids = list(ids)
        if vectors.ndim != 2 or vectors.shape != (len(ids), self.dim):
            raise ValueError(f"expected shape ({len(ids)}, {self.dim}), got {vectors.shape}")
        norms = np.linalg.norm(vectors, axis=1)
        norms[norms == 0] = 1.0
        unit = vectors / norms[:, None]
        occurrences = _last_occurrences(ids)
        fresh: list[tuple[str, int]] = []
        for doc_id, row in occurrences:
            existing = self._pos.get(doc_id)
            if existing is None:
                fresh.append((doc_id, row))
                continue
            self._matrix[existing] = unit[row]
        if fresh:
            rows = np.fromiter((row for _, row in fresh), dtype=np.int64, count=len(fresh))
            self._matrix = np.concatenate([self._matrix, unit[rows]])
            start = len(self._ids)
            for offset, (doc_id, _) in enumerate(fresh):
                self._ids.append(doc_id)
                self._pos[doc_id] = start + offset
            self._id_rank = None
        return len(occurrences)

    def search(self, query: np.ndarray, k: int = 10) -> list[tuple[str, float]]:
        if k <= 0 or not self._ids:
            return []
        query = np.asarray(query, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(query)) or 1.0
        scores = self._matrix @ (query / norm)
        if self._id_rank is None:
            self._id_rank = _compute_id_rank(self._ids)
        return _top_k(scores, self._id_rank, self._ids, k)
