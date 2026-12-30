"""Hybrid retrieval engine (Phase 2) — from scratch: tokenizer, BM25, int8 vector index, embedders,
structure-aware chunking and Reciprocal Rank Fusion. stdlib + numpy + sqlite3 only."""

from .bm25 import BM25Index
from .chunker import Chunk, Chunker, dedupe_chunks
from .embedder import Embedder, HashedNgramEmbedder, OpenAICompatibleEmbedder
from .hybrid import HybridEngine, SearchHit, recency_decay, rrf_fuse
from .tokenizer import Tokenizer
from .vector_index import FloatVectorIndex, Int8VectorIndex, quantize

__all__ = [
    "BM25Index", "Chunk", "Chunker", "Embedder", "FloatVectorIndex", "HashedNgramEmbedder",
    "HybridEngine", "Int8VectorIndex", "OpenAICompatibleEmbedder", "SearchHit", "Tokenizer",
    "dedupe_chunks", "quantize", "recency_decay", "rrf_fuse",
]
