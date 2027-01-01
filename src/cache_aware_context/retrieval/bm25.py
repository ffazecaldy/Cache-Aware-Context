"""Exact BM25 inverted index from scratch (``k1 = 1.5``, ``b = 0.75``).

In-memory structure: ``term -> {doc_id: tf}`` postings plus per-document term counts (needed to
remove/update a document without re-tokenising it). Scores are deterministic: equal scores are
ordered by ``doc_id``.

Persistence: the index is stored in SQLite as one compact row per document (packed term/term-frequency
lists) rather than one row per posting — a 50k-document index stays a 50k-row table and both save and
load are linear passes; the inverted index is rebuilt in memory on load.

    idf(term)        = ln(1 + (N - df + 0.5) / (df + 0.5))            (always positive, Lucene-style; default)
                       ln((N - df + 0.5) / (df + 0.5))                (``idf_mode="okapi"``: the classic BM25Okapi
                       definition, negative values floored at 0.25 * average_idf — exactly what ``rank-bm25`` computes, so
                       the differential oracle in ``tests/test_external_oracles.py`` can assert exact score parity)
    score(q, d)      = sum_t  qtf(t) * idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl))
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from .. import _native
from .tokenizer import Tokenizer

K1 = 1.5
B = 0.75
IDF_MODES = ("lucene", "okapi")
OKAPI_EPSILON = 0.25   # rank-bm25 / Trotman: negative idf -> epsilon * average_idf

_SCHEMA = """
CREATE TABLE IF NOT EXISTS bm25_docs (
    doc_id       TEXT PRIMARY KEY,
    length       INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    meta         TEXT,
    terms        BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS bm25_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "surrogatepass")).hexdigest()


class BM25Index:
    """BM25 over tokenised documents. Incremental add / update / delete, top-k search, SQLite round-trip."""

    def __init__(self, *, k1: float = K1, b: float = B, tokenizer: Tokenizer | None = None, idf_mode: str = "lucene"):
        if idf_mode not in IDF_MODES:
            raise ValueError(f"idf_mode must be one of {IDF_MODES}, got {idf_mode!r}")
        self.k1 = float(k1)
        self.b = float(b)
        self.idf_mode = idf_mode
        self.tokenizer = tokenizer or Tokenizer()
        self._postings: dict[str, dict[str, int]] = {}
        self._doc_terms: dict[str, dict[str, int]] = {}
        self._doc_len: dict[str, int] = {}
        self._doc_hash: dict[str, str] = {}
        self._doc_meta: dict[str, dict[str, Any]] = {}
        self._dirty: set[str] = set()
        self._norms: dict[str, float] = {}  # doc_id -> k1 * (1 - b + b * |d| / avgdl), rebuilt lazily
        self._norms_stale = True
        self._idf: dict[str, float] = {}    # okapi mode only: term -> (floored) idf, rebuilt lazily
        self._idf_stale = True
        self._rust = _native.new_bm25(self.k1, self.b, idf_mode)  # compiled mirror (None without the wheel)

    def _rust_reset(self) -> None:
        self._rust = _native.new_bm25(self.k1, self.b, self.idf_mode)
        if self._rust is not None:
            for doc_id, terms in self._doc_terms.items():
                self._rust.add(doc_id, _native.expand(terms))

    # -- stats -------------------------------------------------------------------------------

    @property
    def n_docs(self) -> int:
        return len(self._doc_len)

    @property
    def total_length(self) -> int:
        return sum(self._doc_len.values())

    @property
    def avgdl(self) -> float:
        n = self.n_docs
        return (self.total_length / n) if n else 0.0

    @property
    def dirty(self) -> set[str]:
        return set(self._dirty)

    def doc_ids(self) -> list[str]:
        return sorted(self._doc_len)

    # -- mutation ----------------------------------------------------------------------------

    def add(self, doc_id: str, text: str, *, mode: str | None = None, meta: Mapping[str, Any] | None = None) -> bool:
        """Index ``text`` under ``doc_id``. Returns False when the content is unchanged (no-op)."""
        digest = content_hash(text)
        if self._doc_hash.get(doc_id) == digest and dict(meta or {}) == self._doc_meta.get(doc_id):
            return False
        self.remove(doc_id)
        terms = self.tokenizer.terms(text, mode=mode)
        self._doc_terms[doc_id] = terms
        self._doc_len[doc_id] = sum(terms.values())
        self._doc_hash[doc_id] = digest
        self._doc_meta[doc_id] = dict(meta or {})
        for term, tf in terms.items():
            self._postings.setdefault(term, {})[doc_id] = tf
        self._dirty.add(doc_id)
        self._norms_stale = True
        self._idf_stale = True
        if self._rust is not None:
            self._rust.add(doc_id, _native.expand(terms))
        return True

    def remove(self, doc_id: str) -> bool:
        terms = self._doc_terms.pop(doc_id, None)
        if terms is None:
            return False
        for term in terms:
            postings = self._postings.get(term)
            if postings is not None:
                postings.pop(doc_id, None)
                if not postings:
                    del self._postings[term]
        self._doc_len.pop(doc_id, None)
        self._doc_hash.pop(doc_id, None)
        self._doc_meta.pop(doc_id, None)
        self._dirty.add(doc_id)  # deletion must reach the persisted table too
        self._norms_stale = True
        self._idf_stale = True
        if self._rust is not None:
            self._rust.remove(doc_id)
        return True

    def clear(self) -> None:
        self._postings.clear(); self._doc_terms.clear(); self._doc_len.clear()
        self._doc_hash.clear(); self._doc_meta.clear(); self._dirty.clear()
        self._norms.clear(); self._norms_stale = True
        self._idf.clear(); self._idf_stale = True
        self._rust_reset()

    # -- scoring -----------------------------------------------------------------------------

    def _length_norms(self) -> dict[str, float]:
        """BM25 length normaliser per document, rebuilt after any mutation (avgdl changes)."""
        if self._norms_stale:
            avgdl = self.avgdl
            base, slope = self.k1 * (1.0 - self.b), (self.k1 * self.b / avgdl) if avgdl else 0.0
            self._norms = {doc_id: base + slope * length for doc_id, length in self._doc_len.items()}
            self._norms_stale = False
        return self._norms

    def _okapi_idf(self) -> dict[str, float]:
        """Classic BM25Okapi idf table (``ln((N - df + 0.5) / (df + 0.5))``, negatives floored at ``0.25 * average_idf``).

        Byte-for-byte the definition ``rank-bm25.BM25Okapi`` uses, so the differential oracle can compare scores exactly.
        """
        if self._idf_stale:
            n = self.n_docs
            raw = {term: (math.log(n - len(p) + 0.5) - math.log(len(p) + 0.5)) for term, p in self._postings.items()} if n else {}
            if raw:
                floor = OKAPI_EPSILON * (sum(raw.values()) / len(raw))
                raw = {term: (floor if value < 0 else value) for term, value in raw.items()}
            self._idf = raw
            self._idf_stale = False
        return self._idf

    def idf(self, term: str) -> float:
        postings = self._postings.get(term)
        df = len(postings) if postings else 0
        n = self.n_docs
        if not n:
            return 0.0
        if self.idf_mode == "okapi":
            return self._okapi_idf().get(term, 0.0)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def score_document(self, doc_id: str, tf: int, term: str) -> float:
        """BM25 term score for one (term, document) pair (exposed for tests)."""
        return self.idf(term) * tf * (self.k1 + 1.0) / (tf + self._length_norms()[doc_id])

    def search(self, query: str, k: int = 10, *, mode: str | None = None) -> list[tuple[str, float]]:
        """Top-k ``(doc_id, score)`` for ``query``; ties broken by ``doc_id`` ascending."""
        if k <= 0 or not self.n_docs:
            return []
        qtf = self.tokenizer.terms(query, mode=mode)
        if not qtf:
            return []
        if self._rust is not None and self._rust.len() == self.n_docs:  # native path: identical scores/ranking (parity-tested)
            return [(str(doc_id), float(score)) for doc_id, score in self._rust.search(_native.expand(qtf), k)]
        norms = self._length_norms()
        k1p1 = self.k1 + 1.0
        scores: dict[str, float] = {}
        for term, q in qtf.items():
            postings = self._postings.get(term)
            if not postings:
                continue
            weight = q * self.idf(term) * k1p1
            for doc_id, tf in postings.items():
                contribution = weight * tf / (tf + norms[doc_id])
                previous = scores.get(doc_id)
                scores[doc_id] = contribution if previous is None else previous + contribution
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return ranked[:k]

    # -- persistence -------------------------------------------------------------------------

    @staticmethod
    def _encode(terms: dict[str, int]) -> bytes:
        items = sorted(terms.items())
        return json.dumps([items], separators=(",", ":")).encode("utf-8")

    @staticmethod
    def _decode(blob: bytes | str) -> dict[str, int]:
        (items,) = json.loads(blob if isinstance(blob, str) else blob.decode("utf-8"))
        return dict(items)

    def save(self, conn: sqlite3.Connection, *, only_dirty: bool = True) -> int:
        """Persist documents (only dirty ones by default; deleted ids are removed). Returns rows written."""
        conn.executescript(_SCHEMA)
        conn.execute("INSERT OR REPLACE INTO bm25_meta(key, value) VALUES('k1', ?)", (str(self.k1),))
        conn.execute("INSERT OR REPLACE INTO bm25_meta(key, value) VALUES('b', ?)", (str(self.b),))
        ids = self._dirty if only_dirty else set(self._doc_len)
        written = 0
        with conn:
            for doc_id in ids:
                if doc_id not in self._doc_terms:
                    conn.execute("DELETE FROM bm25_docs WHERE doc_id = ?", (doc_id,))
                    continue
                conn.execute(
                    "INSERT OR REPLACE INTO bm25_docs(doc_id, length, content_hash, meta, terms) VALUES (?, ?, ?, ?, ?)",
                    (doc_id, self._doc_len[doc_id], self._doc_hash[doc_id],
                     json.dumps(self._doc_meta[doc_id], sort_keys=True), self._encode(self._doc_terms[doc_id])),
                )
                written += 1
        self._dirty.clear()
        return written

    def load(self, conn: sqlite3.Connection) -> int:
        """Rebuild the in-memory index from ``bm25_docs``. Returns the number of documents loaded."""
        self.clear()
        try:
            rows = conn.execute("SELECT doc_id, content_hash, meta, terms FROM bm25_docs").fetchall()
        except sqlite3.OperationalError:
            return 0
        for doc_id, digest, meta, blob in rows:
            terms = self._decode(blob)
            self._doc_terms[doc_id] = terms
            self._doc_len[doc_id] = sum(terms.values())
            self._doc_hash[doc_id] = digest
            self._doc_meta[doc_id] = json.loads(meta) if meta else {}
            for term, tf in terms.items():
                self._postings.setdefault(term, {})[doc_id] = tf
        self._norms_stale = True
        self._idf_stale = True
        self._rust_reset()
        return len(rows)


def rank(doc_ids: Sequence[str], scores: Mapping[str, float]) -> list[str]:
    """Helper: order ``doc_ids`` by descending score, ties by id (used by fusion code and tests)."""
    return sorted(doc_ids, key=lambda d: (-scores.get(d, 0.0), d))
