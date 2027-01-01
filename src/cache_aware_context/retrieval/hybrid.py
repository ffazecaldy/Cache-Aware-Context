"""Hybrid retriever: BM25 + int8 vector search fused with Reciprocal Rank Fusion, with SQLite
persistence for chunks, the BM25 documents and the quantized vectors.

    score(d) = sum over rankings r of  w_r / (k + rank_r(d))      (k = 60 by default; ranks are 1-based)

Optionally every fused score is multiplied by an exponential recency decay ``2 ** (-age / half_life)``
based on the chunk's ``updated_at``. Ties are broken by ``doc_id`` so results are deterministic.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from .. import _native
from pathlib import Path
from typing import Any

import numpy as np

from .bm25 import BM25Index
from .chunker import Chunk, Chunker, dedupe_chunks
from .embedder import Embedder, HashedNgramEmbedder
from .tokenizer import Tokenizer
from .vector_index import Int8VectorIndex

RRF_K = 60
DEFAULT_CANDIDATES = 50
EMBED_BATCH = 256

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    doc_id       TEXT PRIMARY KEY,
    path         TEXT NOT NULL,
    start_line   INTEGER NOT NULL,
    end_line     INTEGER NOT NULL,
    language     TEXT NOT NULL,
    kind         TEXT NOT NULL,
    heading      TEXT NOT NULL DEFAULT '',
    content_hash TEXT NOT NULL,
    text         TEXT NOT NULL,
    source       TEXT NOT NULL DEFAULT 'file',
    updated_at   REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path);
CREATE INDEX IF NOT EXISTS idx_chunks_hash ON chunks(content_hash);
CREATE TABLE IF NOT EXISTS engine_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

MODES = ("hybrid", "bm25", "vector")


def recommended_mode(embedder: Any) -> str:
    """Evidence-based default search mode for an embedder (docs/EXTERNAL_AUDIT.md, BEIR scifact, human qrels).

    ``HashedNgramEmbedder`` is lexical hashing — no neural semantics — so fusing it with BM25 *lowers* quality
    (nDCG@10 52.7 vs 67.9 for BM25 alone): the honest default there is ``bm25``. Real neural embedders (Ollama /
    OpenAI-compatible) keep ``hybrid``.
    """
    return "bm25" if isinstance(embedder, HashedNgramEmbedder) or getattr(embedder, "name", "") == "hashed-ngram" else "hybrid"


def rrf_fuse(rankings: Mapping[str, Sequence[str]], *, k: int = RRF_K, weights: Mapping[str, float] | None = None) -> list[tuple[str, float]]:
    """Fuse named rankings (ordered doc-id lists) with weighted RRF; ties broken by doc_id."""
    fused = _native.rrf(rankings.items(), k, weights.items() if weights else None)  # native when available
    if fused is not None:
        return fused
    scores: dict[str, float] = {}
    for name, ranked in rankings.items():
        weight = float((weights or {}).get(name, 1.0))
        if weight == 0.0:
            continue
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def recency_decay(age_seconds: float, half_life_seconds: float) -> float:
    """Exponential decay factor in (0, 1]: 1 at age 0, 0.5 at one half-life."""
    if half_life_seconds <= 0:
        raise ValueError("half_life_seconds must be positive")
    return float(np.exp2(-max(0.0, float(age_seconds)) / float(half_life_seconds)))


@dataclass(frozen=True, slots=True)
class SearchHit:
    doc_id: str
    score: float
    chunk: Chunk
    ranks: dict[str, int | None]
    recency_factor: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id, "score": round(self.score, 6), "path": self.chunk.path,
            "start_line": self.chunk.start_line, "end_line": self.chunk.end_line,
            "kind": self.chunk.kind, "language": self.chunk.language, "heading": self.chunk.heading,
            "ranks": dict(self.ranks), "recency_factor": None if self.recency_factor is None else round(self.recency_factor, 6),
            "text": self.chunk.text,
        }


@dataclass
class AddResult:
    added: int = 0
    duplicates: int = 0
    removed: int = 0
    doc_ids: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"added": self.added, "duplicates": self.duplicates, "removed": self.removed, "doc_ids": list(self.doc_ids)}


def default_memory_db_path() -> Path:
    override = os.environ.get("CACHE_AWARE_MEMORY_DB")
    if override:
        return Path(override).expanduser()
    from ..paths import default_data_dir
    return default_data_dir() / "memory.db"


def _row_to_chunk(row: sqlite3.Row) -> Chunk:
    return Chunk(doc_id=row["doc_id"], text=row["text"], path=row["path"], start_line=int(row["start_line"]),
                 end_line=int(row["end_line"]), language=row["language"], kind=row["kind"], heading=row["heading"],
                 content_hash=row["content_hash"], updated_at=float(row["updated_at"]))


class HybridEngine:
    """Owns the SQLite store, the BM25 index, the int8 vector index and the embedder."""

    def __init__(self, db_path: str | Path | None = None, *, embedder: Embedder | None = None,
                 chunker: Chunker | None = None, tokenizer: Tokenizer | None = None, rrf_k: int = RRF_K,
                 weights: Mapping[str, float] | None = None, recency_half_life: float | None = None,
                 candidates: int = DEFAULT_CANDIDATES, read_only: bool = False):
        self.db_path = Path(db_path) if db_path is not None else default_memory_db_path()
        self.read_only = read_only
        self._lock = threading.RLock()
        self.chunker = chunker or Chunker()
        self.tokenizer = tokenizer or Tokenizer()
        self.embedder = embedder or HashedNgramEmbedder()
        self.default_mode = recommended_mode(self.embedder)
        self.bm25 = BM25Index(tokenizer=self.tokenizer)
        self.vector = Int8VectorIndex(self.embedder.dim)
        self.rrf_k = int(rrf_k)
        self.weights = dict(weights or {})
        self.recency_half_life = recency_half_life
        self.candidates = int(candidates)
        self._chunks: dict[str, Chunk] = {}
        if read_only:
            if not self.db_path.exists():
                raise FileNotFoundError(f"index db not found: {self.db_path}")
            self._conn = sqlite3.connect(self.db_path.resolve().as_uri() + "?mode=ro", uri=True,
                                         check_same_thread=False, isolation_level=None)
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=5.0, isolation_level=None)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(_SCHEMA)
            self._conn.execute("INSERT OR REPLACE INTO engine_meta(key, value) VALUES('embedder', ?)", (self.embedder.name,))
            self._conn.execute("INSERT OR REPLACE INTO engine_meta(key, value) VALUES('dim', ?)", (str(self.embedder.dim),))
        self._conn.row_factory = sqlite3.Row
        self.reload()

    # -- loading / persistence ------------------------------------------------------------------

    def reload(self) -> None:
        """Rebuild in-memory state from the DB (chunks, BM25 docs, vectors)."""
        with self._lock:
            self._chunks = {}
            for row in self._conn.execute("SELECT * FROM chunks"):
                self._chunks[row["doc_id"]] = _row_to_chunk(row)
            self.bm25.load(self._conn)
            self.vector.load(self._conn)

    def save(self) -> None:
        if self.read_only:
            raise RuntimeError("engine opened read-only")
        with self._lock:
            self.bm25.save(self._conn)
            self.vector.save(self._conn)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "HybridEngine":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {"db": str(self.db_path), "chunks": len(self._chunks), "bm25_docs": self.bm25.n_docs,
                    "vectors": len(self.vector), "dim": self.vector.dim, "embedder": self.embedder.name,
                    "int8_bytes": self.vector.memory_bytes(), "float32_equiv_bytes": self.vector.float32_bytes(),
            "default_mode": self.default_mode, "backend": _native.active_backend()}

    def get(self, doc_id: str) -> Chunk | None:
        return self._chunks.get(doc_id)

    def chunks_for_path(self, path: str) -> list[Chunk]:
        return sorted((c for c in self._chunks.values() if c.path == path), key=lambda c: c.start_line)

    # -- mutation --------------------------------------------------------------------------------

    def add_chunks(self, chunks: Iterable[Chunk], *, source: str = "file", replace_paths: Iterable[str] = ()) -> AddResult:
        """Index chunks. Duplicates (by content hash) are skipped; every existing chunk of a path in
        ``replace_paths`` is dropped first so re-indexing a changed file leaves no stale rows."""
        if self.read_only:
            raise RuntimeError("engine opened read-only")
        result = AddResult()
        now = time.time()
        with self._lock:
            unique, duplicates = dedupe_chunks(chunks)
            result.duplicates = len(duplicates)
            new_hashes = {c.content_hash for c in unique}
            # Re-indexing a path: drop its stale chunks, keep the ones whose content is unchanged.
            for path in replace_paths:
                for doc_id, existing in list(self._chunks.items()):
                    if existing.path == path and existing.content_hash not in new_hashes:
                        result.removed += 1
                        self.bm25.remove(doc_id)
                        self.vector.remove(doc_id)
                        self._chunks.pop(doc_id, None)
                        self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            known_hashes = {c.content_hash for c in self._chunks.values()}
            fresh: list[Chunk] = []
            for chunk in unique:
                if chunk.content_hash in known_hashes or chunk.doc_id in self._chunks:
                    result.duplicates += 1
                    continue
                known_hashes.add(chunk.content_hash)
                fresh.append(Chunk(**{**chunk.as_dict(), "updated_at": chunk.updated_at or now}))
            if fresh:
                for chunk in fresh:
                    mode = "code" if chunk.kind == "code" else "text"
                    self.bm25.add(chunk.doc_id, chunk.text, mode=mode, meta={"path": chunk.path, "kind": chunk.kind})
                vectors = self._embed([c.text for c in fresh])
                self.vector.add([c.doc_id for c in fresh], vectors)
                self._conn.executemany(
                    "INSERT OR REPLACE INTO chunks(doc_id, path, start_line, end_line, language, kind, heading, content_hash, text, source, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [(c.doc_id, c.path, c.start_line, c.end_line, c.language, c.kind, c.heading, c.content_hash, c.text, source, c.updated_at) for c in fresh],
                )
                for chunk in fresh:
                    self._chunks[chunk.doc_id] = chunk
            result.added = len(fresh)
            result.doc_ids = [c.doc_id for c in fresh]
            self.save()
        return result

    def add_text(self, text: str, *, path: str, source: str = "memory", language: str | None = None) -> list[str]:
        if not text or not text.strip():
            return []
        chunks = self.chunker.chunk_text(text, path=path, language=language)
        return self.add_chunks(chunks, source=source, replace_paths=(path,)).doc_ids

    def index_path(self, root: str | Path, *, include: Iterable[str] | None = None, exclude: Iterable[str] | None = None) -> AddResult:
        """Chunk and index a file or directory tree (replacing any previous chunks of those paths)."""
        root_path = Path(root)
        kwargs: dict[str, Any] = {}
        if include:
            kwargs["include"] = include
        if exclude:
            kwargs["exclude"] = exclude
        if root_path.is_dir():
            chunks = self.chunker.chunk_tree(root_path, **kwargs)
        elif root_path.is_file():
            from .chunker import LANGUAGE_BY_EXT
            language = LANGUAGE_BY_EXT.get(root_path.suffix.lower(), "text")
            text = root_path.read_bytes().decode("utf-8", errors="replace")
            chunks = self.chunker.chunk_text(text, path=root_path.name, language=language)
        else:
            raise FileNotFoundError(str(root))
        return self.add_chunks(chunks, source="file", replace_paths=sorted({c.path for c in chunks}))

    def remove_path(self, path: str) -> int:
        with self._lock:
            removed = self._remove_path(path)
            if removed:
                self.save()
            return removed

    def _remove_path(self, path: str) -> int:
        doomed = [doc_id for doc_id, c in self._chunks.items() if c.path == path]
        for doc_id in doomed:
            self.bm25.remove(doc_id)
            self.vector.remove(doc_id)
            self._chunks.pop(doc_id, None)
            self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        return len(doomed)

    def _embed(self, texts: list[str]) -> np.ndarray:
        parts = [self.embedder.embed(texts[i:i + EMBED_BATCH]) for i in range(0, len(texts), EMBED_BATCH)]
        return np.concatenate(parts) if len(parts) > 1 else parts[0]

    # -- search ---------------------------------------------------------------------------------

    def search(self, query: str, k: int = 10, *, mode: str | None = None, candidates: int | None = None) -> list[SearchHit]:
        mode = mode or self.default_mode   # embedder-aware default: bm25 for lexical hashing, hybrid for neural embedders
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if k <= 0 or not query.strip():
            return []
        candidates = candidates or self.candidates
        with self._lock:
            rankings: dict[str, list[str]] = {}
            if mode in ("hybrid", "bm25"):
                rankings["bm25"] = [doc_id for doc_id, _ in self.bm25.search(query, candidates)]
            if mode in ("hybrid", "vector") and len(self.vector):
                query_vector = self.embedder.embed([query])[0]
                rankings["vector"] = [doc_id for doc_id, _ in self.vector.search(query_vector, candidates)]
            fused = rrf_fuse(rankings, k=self.rrf_k, weights=self.weights)
            hits: list[SearchHit] = []
            now = time.time()
            for doc_id, score in fused:
                chunk = self._chunks.get(doc_id)
                if chunk is None:
                    continue
                factor = None
                if self.recency_half_life:
                    factor = recency_decay(now - chunk.updated_at, self.recency_half_life)
                    score *= factor
                hits.append(SearchHit(doc_id, score, chunk, {name: (ranked.index(doc_id) + 1 if doc_id in ranked else None) for name, ranked in rankings.items()}, factor))
            hits.sort(key=lambda h: (-h.score, h.doc_id))
            return hits[:k]

    def search_many(self, queries: Sequence[str], k: int = 10, **kwargs: Any) -> list[list[SearchHit]]:
        return [self.search(q, k, **kwargs) for q in queries]


def format_hits(hits: Sequence[SearchHit], *, width: int = 100) -> str:
    """Human-readable listing for the CLI."""
    lines: list[str] = []
    for rank, hit in enumerate(hits, start=1):
        source = " ".join(f"{name}#{r}" if r else f"{name}:-" for name, r in sorted(hit.ranks.items()))
        preview = " ".join(hit.chunk.text.split())[:width]
        lines.append(f"{rank:>2}. {hit.score:.4f}  {hit.chunk.path}:{hit.chunk.start_line}-{hit.chunk.end_line}  [{source}]")
        if hit.chunk.heading:
            lines.append(f"      heading: {hit.chunk.heading}")
        lines.append(f"      {preview}")
    return "\n".join(lines)


def hits_to_json(hits: Sequence[SearchHit]) -> str:
    return json.dumps([h.to_dict() for h in hits], indent=2, ensure_ascii=False)
