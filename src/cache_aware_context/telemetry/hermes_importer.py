"""Read-only import of past Hermes sessions (``$HERMES_HOME/state.db``) into the local telemetry DB — and, opt-in,
of past local conversations into the hybrid memory index.

* ``state.db`` is opened strictly read-only (``file:…?mode=ro``, ``uri=True``, ``PRAGMA query_only=ON``) and is never
  created, migrated or written; a missing file is an error, not an empty import.
* Each historical session becomes ONE ``sessions`` row + ONE aggregate ``api_calls`` row tagged
  ``source = 'hermes_history'`` (plugin rows stay ``'live_plugin'``). Re-running is idempotent and never touches a
  session the plugin already recorded live.
* ``--include-memory`` chunks the text of past user/assistant messages into ``memory.db`` (deduplicated by content hash,
  100% local, deterministic paths so re-runs are no-ops).

Nothing here prints or logs message content: reports are counts only.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..paths import default_db_path
from ..plugin.deploy import resolve_hermes_home
from ..retrieval.embedder import HashedNgramEmbedder
from ..retrieval.hybrid import HybridEngine, default_memory_db_path
from .store import SOURCE_HISTORY, SOURCE_LIVE, TelemetryStore

#: Session sources that are past *local conversations* worth remembering (cron jobs, subagents and tool turns are not).
MEMORY_SESSION_SOURCES = ("desktop", "cli", "tui", "local")
MIN_MESSAGE_CHARS = 40
MEMORY_BATCH = 400


class HermesHistoryError(RuntimeError):
    """The history DB is missing or unreadable (read-only access refused, schema not recognised)."""


@dataclass
class ImportReport:
    hermes_db: str
    telemetry_db: str
    memory_db: str | None
    dry_run: bool
    sessions_found: int = 0
    sessions_imported: int = 0
    sessions_already_imported: int = 0
    sessions_skipped_live: int = 0
    sessions_empty: int = 0
    aggregate_rows: int = 0
    memory_sessions: int = 0
    memory_messages: int = 0
    memory_chunks_added: int = 0
    memory_duplicates: int = 0
    elapsed_s: float = 0.0
    by_source: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_hermes_state_db(hermes_home: str | Path | None = None) -> Path:
    """``$HERMES_HOME/state.db`` (HERMES_HOME env, else the platform default)."""
    return Path(hermes_home) / "state.db" if hermes_home else resolve_hermes_home() / "state.db"


def open_history_readonly(hermes_db: str | Path) -> sqlite3.Connection:
    """Open ``state.db`` read-only + ``query_only``. Raises ``HermesHistoryError`` if it is missing or not a SQLite DB."""
    path = Path(hermes_db)
    if not path.is_file():
        raise HermesHistoryError(f"Hermes state.db not found: {path}")
    try:
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, check_same_thread=False)
        conn.execute("PRAGMA query_only=ON")
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if not {"sessions", "messages"} <= tables:
            raise HermesHistoryError("state.db does not look like a Hermes state DB (sessions/messages tables missing)")
    except sqlite3.Error as exc:
        raise HermesHistoryError(f"cannot open {path} read-only: {exc}") from exc
    conn.row_factory = sqlite3.Row
    return conn


class HermesHistoryImporter:
    """Import past Hermes sessions into ``telemetry_db`` (aggregates) and optionally ``memory_db`` (conversation text)."""

    def __init__(self, hermes_db: str | Path | None = None, telemetry_db: str | Path | None = None,
                 memory_db: str | Path | None = None, *, memory_dim: int = 384, memory_sources: Iterable[str] = MEMORY_SESSION_SOURCES):
        self.hermes_db = Path(hermes_db) if hermes_db else default_hermes_state_db()
        self.telemetry_db = Path(telemetry_db) if telemetry_db else default_db_path()
        self.memory_db = Path(memory_db) if memory_db is not None else None
        self.memory_dim = int(memory_dim)
        self.memory_sources = tuple(memory_sources)

    # -- history (read-only) -----------------------------------------------------------------------

    def read_sessions(self) -> list[dict[str, Any]]:
        """Historical sessions with any usage, oldest first. Only aggregate columns are read — never content."""
        with open_history_readonly(self.hermes_db) as conn:
            rows = conn.execute(
                """
                SELECT id, source, model, started_at, ended_at, message_count, tool_call_count,
                       input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, reasoning_tokens, api_call_count
                FROM sessions ORDER BY started_at ASC
                """
            ).fetchall()
        sessions = []
        for row in rows:
            record = dict(row)
            prompt = int(record.get("input_tokens") or 0) + int(record.get("cache_read_tokens") or 0) + int(record.get("cache_write_tokens") or 0)
            if prompt <= 0 and int(record.get("output_tokens") or 0) <= 0 and int(record.get("api_call_count") or 0) <= 0:
                continue
            record["prompt_tokens"] = prompt
            sessions.append(record)
        return sessions

    def read_conversation_messages(self) -> Iterator[tuple[str, str, float, str]]:
        """Yields ``(session_id, message_id, timestamp, content)`` for past user/assistant text worth remembering.

        Superseded (``active = 0``), compacted and system-ish rows (``display_kind`` not None) are skipped, as are sessions
        from non-conversational sources. Content never leaves this process.
        """
        with open_history_readonly(self.hermes_db) as conn:
            placeholders = ",".join("?" for _ in self.memory_sources)
            cursor = conn.execute(
                f"""
                SELECT m.session_id, m.id, m.timestamp, m.content
                FROM messages m JOIN sessions s ON s.id = m.session_id
                WHERE s.source IN ({placeholders}) AND m.role IN ('user', 'assistant') AND m.active = 1
                  AND typeof(m.content) = 'text' AND length(m.content) >= ? AND m.display_kind IS NULL
                ORDER BY m.session_id, m.timestamp
                """,
                (*self.memory_sources, MIN_MESSAGE_CHARS),
            )
            for row in cursor:
                yield row[0], row[1], float(row[2] or 0.0), row[3]

    # -- import ------------------------------------------------------------------------------------

    def run(self, *, include_memory: bool = False, dry_run: bool = False) -> ImportReport:
        started = time.perf_counter()
        sessions = self.read_sessions()
        report = ImportReport(hermes_db=str(self.hermes_db), telemetry_db=str(self.telemetry_db),
                              memory_db=str(self.memory_db) if include_memory else None, dry_run=bool(dry_run),
                              sessions_found=len(sessions), by_source={})
        for record in sessions:
            report.by_source[str(record.get("source") or "unknown")] = report.by_source.get(str(record.get("source") or "unknown"), 0) + 1
        # Imported rows are keyed by the Hermes *home* directory (the plugin's own ``hermes_home`` convention), but live rows
        # are matched by session id across every home so a session the plugin already recorded is never counted twice.
        home_key = str(self.hermes_db.resolve().parent)
        if dry_run:
            # read-only pass: an existing telemetry DB is opened mode=ro, a missing one simply means nothing to skip
            existing: dict[str, str] = {}
            if self.telemetry_db.exists():
                with TelemetryStore(self.telemetry_db, read_only=True) as store:
                    existing = store.session_sources()
            for record in sessions:
                self._classify(record, existing, report)
        else:
            with TelemetryStore(self.telemetry_db) as store:
                existing = store.session_sources()
                for record in sessions:
                    if not self._classify(record, existing, report):
                        continue
                    store.record_imported_session(
                        hermes_home=home_key, session_id=str(record["id"]), model=record.get("model"), platform=record.get("source"),
                        started_at=float(record.get("started_at") or 0.0), ended_at=record.get("ended_at"),
                        message_count=int(record.get("message_count") or 0), tool_calls=int(record.get("tool_call_count") or 0),
                        api_calls=int(record.get("api_call_count") or 0), prompt_tokens=int(record["prompt_tokens"]),
                        cached_tokens=int(record.get("cache_read_tokens") or 0), completion_tokens=int(record.get("output_tokens") or 0),
                        reasoning_tokens=int(record.get("reasoning_tokens") or 0), cache_write_tokens=int(record.get("cache_write_tokens") or 0),
                    )
                    report.aggregate_rows += 1
                store.set_meta("hermes_history_import", json.dumps({"ts": time.time(), "imported": report.sessions_imported,
                                                                    "found": report.sessions_found, "hermes_db": home_key}))
        if include_memory:
            self.index_memory(report, dry_run=dry_run)
        report.elapsed_s = round(time.perf_counter() - started, 3)
        return report

    def _classify(self, record: dict[str, Any], existing: dict[str, str], report: ImportReport) -> bool:
        """Count the session in the report; ``True`` when it should be (or would be) imported."""
        source = existing.get(str(record["id"]))
        if source == SOURCE_LIVE:
            report.sessions_skipped_live += 1
            return False
        if source == SOURCE_HISTORY:
            report.sessions_already_imported += 1
            return False
        report.sessions_imported += 1
        return True

    def index_memory(self, report: ImportReport, *, dry_run: bool = False) -> None:
        """Chunk past conversation text into ``memory.db`` (deterministic paths + content-hash dedupe => idempotent)."""
        target = self.memory_db or default_memory_db_path()
        report.memory_db = str(target)
        report.dry_run = bool(dry_run)
        if dry_run:
            seen_sessions: set[str] = set()
            for session_id, _message_id, _ts, _content in self.read_conversation_messages():
                seen_sessions.add(session_id)
                report.memory_messages += 1
            report.memory_sessions = len(seen_sessions)
            return
        assert target is not None
        with HybridEngine(target, embedder=HashedNgramEmbedder(self.memory_dim)) as engine:
            batch: list = []
            seen_sessions: set[str] = set()

            def flush() -> None:
                nonlocal batch
                if batch:
                    result = engine.add_chunks(batch, source=SOURCE_HISTORY)
                    report.memory_chunks_added += result.added
                    report.memory_duplicates += result.duplicates
                    batch = []

            for session_id, message_id, ts, content in self.read_conversation_messages():
                seen_sessions.add(session_id)
                report.memory_messages += 1
                path = f"history/{_session_slug(session_id)}/{_message_slug(message_id, ts)}.md"
                batch.extend(engine.chunker.chunk_text(content, path=path, language="markdown"))
                if len(batch) >= MEMORY_BATCH:
                    flush()
            flush()
            report.memory_sessions = len(seen_sessions)


def _session_slug(session_id: str) -> str:
    """Stable, non-reversible directory name for a session (the real id never becomes a path)."""
    import hashlib

    return hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:12]


def _message_slug(message_id: Any, ts: float) -> str:
    return f"m-{int(ts * 1000):013d}-{str(message_id)[:8]}"
