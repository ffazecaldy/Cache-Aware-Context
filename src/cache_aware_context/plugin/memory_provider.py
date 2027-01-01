"""CacheAwareMemoryProvider — a Hermes ``MemoryProvider`` backed by the Phase 2 hybrid engine.

Contract (verified, docs/HERMES_PLUGIN_CONTRACT.md §3, ``agent/memory_provider.py``): abstract ``name``,
``is_available()``, ``initialize(session_id, **kwargs)``, ``get_tool_schemas()``; hooks ``prefetch``,
``sync_turn``, ``on_pre_compress``, ``on_session_end``, ``shutdown``, ``recall_status``,
``system_prompt_block``. The host calls ``initialize`` with ``hermes_home``, ``platform`` and
``agent_context`` ("primary" | "subagent" | "cron" | "flush") — non-primary contexts skip writes.
Tool names must not collide with core tools, hence the ``cache_memory_*`` prefix.

Discovered from ``$HERMES_HOME/plugins/cache-aware-memory/`` when ``memory.provider`` names it.
Index DB: ``%LOCALAPPDATA%\\cache-aware-context\\memory.db`` (``CACHE_AWARE_MEMORY_DB`` overrides).
Outside Hermes (unit tests) the ABC is unavailable; a structural stand-in with the same defaults is used.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..retrieval.chunker import Chunk, Chunker
from ..retrieval.embedder import Embedder, embedder_from_env
from .. import _native
from ..retrieval.hybrid import HybridEngine, SearchHit, default_memory_db_path
from ..telemetry.store import TelemetryStore

logger = logging.getLogger("cache_aware_context.memory_provider")

PROVIDER_NAME = "cache-aware-memory"
SEARCH_TOOL = "cache_memory_search"
ADD_TOOL = "cache_memory_add"
PREFETCH_HITS = 3
PREFETCH_CHARS = 1500
EXCERPT_CHARS = 300
MIN_TURN_CHARS = 40
WRITE_CONTEXTS = ("primary",)


def _load_abc():
    try:
        import agent.memory_provider as mp  # type: ignore[import-not-found]
    except ImportError:
        return None
    return mp


_MP = _load_abc()

if _MP is not None:
    _Base = _MP.MemoryProvider
    RecallStatus = _MP.RecallStatus
    is_trivial_prompt = _MP.is_trivial_prompt
else:
    from dataclasses import dataclass

    class _Base:  # test-only structural mirror of agent/memory_provider.py concrete defaults
        pre_compress_checkpoint_api_version = 1

        @property
        def name(self) -> str:  # pragma: no cover - abstract
            raise NotImplementedError

        def is_available(self) -> bool:  # pragma: no cover - abstract
            raise NotImplementedError

        def initialize(self, session_id: str, **kwargs) -> None:  # pragma: no cover - abstract
            raise NotImplementedError

        def get_tool_schemas(self) -> list[dict[str, Any]]:  # pragma: no cover - abstract
            raise NotImplementedError

        def bind_store(self, store) -> None:
            return None

        def unavailable_reason(self) -> str:
            return ""

        def system_prompt_block(self) -> str:
            return ""

        def prefetch(self, query: str, *, session_id: str = "") -> str:
            return ""

        def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
            return None

        def recall_status(self):
            return None

        def sync_turn(self, user_content: str, assistant_content: str, *, session_id: str = "",
                      messages=None, turn_author=None) -> None:
            return None

        def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs) -> str:
            raise NotImplementedError(f"Provider {self.name} does not handle tool {tool_name}")

        def shutdown(self) -> None:
            return None

        def on_turn_start(self, turn_number: int, message: str, **kwargs) -> None:
            return None

        def identity_signature(self) -> dict[str, Any]:
            return {}

        def on_session_end(self, messages: list[dict[str, Any]]) -> None:
            return None

        def on_session_switch(self, new_session_id: str, *, parent_session_id: str = "", reset: bool = False,
                              rewound: bool = False, **kwargs) -> None:
            return None

        def on_pre_compress(self, messages: list[dict[str, Any]]) -> str:
            return ""

        def on_delegation(self, task: str, result: str, *, child_session_id: str = "", **kwargs) -> None:
            return None

        def get_config_schema(self) -> list[dict[str, Any]]:
            return []

        def on_memory_write(self, action: str, target: str, content: str, metadata=None) -> None:
            return None

        def backup_paths(self) -> list[str]:
            return []

    @dataclass(frozen=True)
    class RecallStatus:  # mirror of agent.memory_provider.RecallStatus
        provider_label: str
        count: int
        glyph: str = "🧠"

    _TRIVIAL = re.compile(
        r"^(yes|no|ok|okay|sure|thanks|thank you|y|n|yep|nope|yeah|nah|hi|hey|hello|yo|sup|continue|go ahead|do it|"
        r"proceed|got it|cool|nice|great|done|next|lgtm|k)[\s!?.:;,\"'~\u2018\u2019\u201c\u201d\u2014\u2013\u2026()\[\]{}<>*&^%$#@!+=`\u00a0]*$",
        re.IGNORECASE,
    )

    def is_trivial_prompt(text):  # mirror of agent.memory_provider.is_trivial_prompt
        stripped = (text or "").strip()
        return not stripped or stripped.startswith("/") or bool(_TRIVIAL.match(stripped))


def _excerpt(text: str, limit: int = EXCERPT_CHARS) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[:limit] + "…"


def _turn_hash(user_content: str, assistant_content: str) -> str:
    return hashlib.sha1(f"{user_content}\x1f{assistant_content}".encode("utf-8", "surrogatepass")).hexdigest()


class CacheAwareMemoryProvider(_Base):  # type: ignore[misc,valid-type]
    """Hybrid (BM25 + int8 vectors + RRF) local memory: indexes turns and compressed context, recalls via prefetch/tools."""

    def __init__(self, *, db_path: str | Path | None = None, embedder: Embedder | None = None, chunker: Chunker | None = None):
        self._db_path = Path(db_path) if db_path is not None else None
        self._embedder = embedder
        self._chunker = chunker
        self._engine: HybridEngine | None = None
        self._lock = threading.RLock()
        self._session_id: str | None = None
        self._hermes_home: str | None = None
        self._platform: str | None = None
        self._agent_context: str | None = None
        self._writes = False
        self._last_recall = None
        self._seen_turns: set[str] = set()
        self._telemetry: TelemetryStore | None = None  # observability only (retrieval_events), opened lazily
        self.counters = {"turns_indexed": 0, "turns_skipped": 0, "compressed_indexed": 0, "prefetches": 0, "prefetch_hits": 0, "retrieval_events": 0}

    # -- identity / availability ---------------------------------------------------------------

    @property
    def name(self) -> str:
        return PROVIDER_NAME

    def is_available(self) -> bool:
        """Config/deps only, no network: numpy (the vector index) must be importable."""
        try:
            import numpy  # noqa: F401
        except Exception:
            return False
        return True

    def unavailable_reason(self) -> str:
        return "" if self.is_available() else "numpy is required for the int8 vector index"

    def identity_signature(self) -> dict[str, Any]:
        # The DB path names the memory this profile reads; a change must rebuild cached gateway agents.
        return {"cache_aware_memory_db": str(self._db_path or default_memory_db_path())}

    def backup_paths(self) -> list[str]:
        path = self._db_path or default_memory_db_path()
        return [str(path)] if path.exists() else []

    # -- lifecycle -------------------------------------------------------------------------------

    def initialize(self, session_id: str, **kwargs) -> None:
        self._session_id = session_id
        self._hermes_home = kwargs.get("hermes_home")
        self._platform = kwargs.get("platform")
        context = kwargs.get("agent_context") or ("subagent" if self._platform in ("cron", "subagent") else "primary")
        self._agent_context = context
        self._writes = context in WRITE_CONTEXTS
        with self._lock:
            self._engine = HybridEngine(self._db_path, embedder=self._embedder or embedder_from_env(), chunker=self._chunker)

    @property
    def engine(self) -> HybridEngine | None:
        return self._engine

    @property
    def writes_enabled(self) -> bool:
        return self._writes

    @property
    def session_id(self) -> str | None:
        return self._session_id

    def on_session_switch(self, new_session_id: str, *, parent_session_id: str = "", reset: bool = False, rewound: bool = False, **kwargs) -> None:
        self._session_id = new_session_id
        if reset:
            self._seen_turns.clear()

    def on_session_end(self, messages: list[dict[str, Any]]) -> None:
        with self._lock:
            if self._engine is not None:
                self._engine.save()

    def shutdown(self) -> None:
        with self._lock:
            if self._telemetry is not None:
                try:
                    self._telemetry.close()
                except Exception as exc:  # observability only
                    logger.debug("cache-aware-memory: telemetry close failed: %s", exc)
                self._telemetry = None
            if self._engine is not None:
                self._engine.save()
                self._engine.close()
                self._engine = None

    # -- prompt / tools ----------------------------------------------------------------------------

    def system_prompt_block(self) -> str:
        return ("Local hybrid memory is available: call `cache_memory_search` to recall earlier turns, compressed "
                "context or indexed notes, and `cache_memory_add` to store durable facts.")

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "name": SEARCH_TOOL,
                "description": "Search the local hybrid memory (BM25 + int8 vector + RRF) for earlier turns, compressed context or stored notes.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "What to recall (keywords, identifiers or a question)."},
                        "k": {"type": "integer", "description": "Max results (default 5, max 20).", "minimum": 1, "maximum": 20},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": ADD_TOOL,
                "description": "Store a note in the local hybrid memory so later sessions can recall it.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "The note to remember."},
                        "title": {"type": "string", "description": "Optional short title used as the memory path."},
                    },
                    "required": ["text"],
                },
            },
        ]

    def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs) -> str:
        args = args if isinstance(args, dict) else {}
        try:
            if tool_name == SEARCH_TOOL:
                query = str(args.get("query", "")).strip()
                k = max(1, min(int(args.get("k") or 5), 20))
                started = time.perf_counter()
                hits = self.search(query, k)
                self._log_retrieval(query, self.search_mode, hits, started)
                return json.dumps({"success": True, "query": query, "count": len(hits), "results": [
                    {"path": h.chunk.path, "lines": [h.chunk.start_line, h.chunk.end_line], "score": round(h.score, 6),
                     "ranks": h.ranks, "text": _excerpt(h.chunk.text, 600)} for h in hits]})
            if tool_name == ADD_TOOL:
                text = str(args.get("text", "")).strip()
                if not text:
                    return json.dumps({"success": False, "error": "text is required"})
                title = str(args.get("title") or "").strip()
                doc_ids = self.add_note(text, title=title)
                return json.dumps({"success": True, "added": len(doc_ids), "doc_ids": doc_ids})
        except Exception as exc:  # a provider tool must answer with JSON, never raise into the loop
            logger.debug("cache-aware-memory tool %s failed: %s", tool_name, exc)
            return json.dumps({"success": False, "error": str(exc)})
        return json.dumps({"success": False, "error": f"Unknown memory tool: {tool_name}"})

    # -- recall -------------------------------------------------------------------------------------

    def search(self, query: str, k: int = 5):
        with self._lock:
            return self._engine.search(query, k) if self._engine is not None and query.strip() else []

    @property
    def search_mode(self) -> str:
        """Mode the last searches ran in — the engine's embedder-aware default (bm25 for lexical hashing, hybrid for neural)."""
        with self._lock:
            return self._engine.default_mode if self._engine is not None else "hybrid"

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """Formatted recall context for the upcoming turn; "" for trivial prompts or nothing found."""
        if is_trivial_prompt(query):
            return ""
        started = time.perf_counter()
        hits = self.search(query, PREFETCH_HITS)
        self._log_retrieval(query, self.search_mode, hits, started)
        with self._lock:
            self.counters["prefetches"] += 1
            self.counters["prefetch_hits"] += len(hits)
            self._last_recall = RecallStatus(PROVIDER_NAME, len(hits)) if hits else None
        if not hits:
            return ""
        lines = [f'<memory provider="{PROVIDER_NAME}">']
        for hit in hits:
            lines.append(f"- [{hit.chunk.path}:{hit.chunk.start_line}-{hit.chunk.end_line}] {_excerpt(hit.chunk.text)}")
        lines.append("</memory>")
        block = "\n".join(lines)
        return block if len(block) <= PREFETCH_CHARS else block[:PREFETCH_CHARS - len("</memory>")] + "\n</memory>"

    def recall_status(self):
        return self._last_recall

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        return None  # search is synchronous: the hashed embedder costs well under a millisecond

    # -- ingestion ----------------------------------------------------------------------------------

    def add_note(self, text: str, *, title: str = "") -> list[str]:
        """Index a standalone note (tool call). Returns the chunk ids."""
        path = f"notes/{_safe_segment(title) or hashlib.sha1(text.encode('utf-8', 'surrogatepass')).hexdigest()[:10]}.md"
        with self._lock:
            if self._engine is None or not text.strip():
                return []
            return self._engine.add_text(text, path=path, source="note", language="markdown")

    def sync_turn(self, user_content: str, assistant_content: str, *, session_id: str = "",
                  messages=None, turn_author=None) -> None:
        """Persist a completed turn as one memory entry (non-primary contexts and tiny turns are skipped)."""
        if not self._writes or self._engine is None:
            return
        user, assistant = (user_content or "").strip(), (assistant_content or "").strip()
        if len(user) + len(assistant) < MIN_TURN_CHARS:
            with self._lock:
                self.counters["turns_skipped"] += 1
            return
        digest = _turn_hash(user, assistant)
        with self._lock:
            if digest in self._seen_turns:
                return
            self._seen_turns.add(digest)
            sid = session_id or self._session_id or "unknown"
            text = f"User: {user}\nAssistant: {assistant}"
            chunks = self._engine.chunker.chunk_text(text, path=f"turns/{sid}/{digest[:10]}.md", language="markdown")
            self._engine.add_chunks(chunks, source="turn")
            self.counters["turns_indexed"] += 1

    def on_pre_compress(self, messages: list[dict[str, Any]]) -> str:
        """Index the user/assistant text that is about to be compacted away so it stays recallable."""
        if not self._writes or self._engine is None or not isinstance(messages, list):
            return ""
        indexed = 0
        with self._lock:
            sid = self._session_id or "unknown"
            for row in messages:
                if not isinstance(row, dict) or row.get("role") not in ("user", "assistant"):
                    continue
                content = row.get("content")
                if not isinstance(content, str) or len(content.strip()) < MIN_TURN_CHARS:
                    continue
                digest = hashlib.sha1(content.encode("utf-8", "surrogatepass")).hexdigest()
                if digest in self._seen_turns:
                    continue
                self._seen_turns.add(digest)
                chunks = self._engine.chunker.chunk_text(content, path=f"compressed/{sid}/{digest[:10]}.md", language="markdown")
                self._engine.add_chunks(chunks, source="compressed")
                indexed += 1
            self.counters["compressed_indexed"] += indexed
        return ""

    # -- observability -----------------------------------------------------------------------------

    def _log_retrieval(self, query: str, mode: str, hits: Sequence[SearchHit], started: float) -> None:
        """One ``retrieval_events`` row per retrieval; fail-safe (never raises into the host)."""
        try:
            with self._lock:
                if self._telemetry is None:
                    self._telemetry = TelemetryStore()  # default telemetry DB (CACHE_AWARE_CONTEXT_DB)
                latency_ms = (time.perf_counter() - started) * 1000.0
                self._telemetry.record_retrieval_event(
                    self._session_id or "(unknown)", query_preview=query, mode=mode, hits_count=len(hits),
                    top_score=hits[0].score if hits else None, latency_ms=latency_ms,
                    top_sources=[{"source": h.chunk.path.split("/", 1)[0], "score": round(h.score, 6)} for h in hits[:5]],
                )
                self.counters["retrieval_events"] += 1
        except Exception as exc:
            logger.debug("cache-aware-memory: retrieval event telemetry failed: %s", exc)

    # -- diagnostics -------------------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        with self._lock:
            data = dict(self.counters)
            data.update({"provider": PROVIDER_NAME, "session_id": self._session_id, "agent_context": self._agent_context,
                         "writes": self._writes, "db": str(self._db_path or default_memory_db_path()),
                         "backend": _native.active_backend(), "search_mode": self.search_mode})
            if self._engine is not None:
                data["engine"] = self._engine.stats()
            return data


def _safe_segment(text: str, limit: int = 48) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", text.strip()).strip("-.")
    return cleaned[:limit].lower()


def format_turn(user_content: str, assistant_content: str) -> str:
    return f"User: {user_content}\nAssistant: {assistant_content}"
