"""SQLite telemetry store (Phase 1). Stdlib ``sqlite3`` only — no ORM, no third-party deps.

Schema (versioned in ``meta.schema_version``):

    sessions       one row per (hermes_home, session_id): model, platform, counters, start/end
    api_calls      one row per provider response seen by ContextEngine.update_from_response()
    turns          one row per finalized turn (on_turn_snapshot): usage, tool-call hashes, loop flags
    compactions    compaction attempts (on_compaction_started / on_compaction_ended)
    loop_warnings  one row per detected loop signal, linked to its turn

Concurrency: one connection per store, ``check_same_thread=False`` behind an ``RLock`` (Hermes may
invoke engine hooks from pooled compression threads), WAL journal + busy timeout so several Hermes
processes (desktop app, CLI, gateway) can append to the same file. Every write is its own
autocommit transaction so a crash never leaves a half-written turn.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..paths import default_db_path
from .analyzer import SessionMetrics, aggregate, session_metrics
from .loopguard import MIN_SEQUENCE_LEN, WARNING_SEQUENCE_REPEAT, SequenceAnalysis, canonical_json

SCHEMA_VERSION = 4  # 2: guardrail_interventions + context_packs · 3: pack_events + retrieval_events · 4: source columns (additive)

#: Additive column migrations for DBs created before schema 4 (IF NOT EXISTS DDL cannot alter existing tables).
COLUMN_MIGRATIONS = (
    ("sessions", "source", "TEXT NOT NULL DEFAULT 'live_plugin'"),
    ("api_calls", "source", "TEXT NOT NULL DEFAULT 'live_plugin'"),
)
SOURCE_LIVE = "live_plugin"          # rows written by the plugin while Hermes runs
SOURCE_HISTORY = "hermes_history"    # aggregates imported from $HERMES_HOME/state.db (never overwrite live rows)

#: Canonical usage buckets exactly as Hermes builds ``usage_dict`` (agent/turn_usage.py:199-208).
USAGE_INT_KEYS = (
    "prompt_tokens", "cached_tokens", "input_tokens", "completion_tokens",
    "cache_write_tokens", "reasoning_tokens", "total_tokens",
)
#: Hermes names prompt-cache reads ``cache_read_tokens``; our column is ``cached_tokens``.
_ALIASES: dict[str, tuple[str, ...]] = {"cached_tokens": ("cache_read_tokens", "cached_tokens")}

DDL = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    hermes_home       TEXT NOT NULL,
    session_id        TEXT NOT NULL,
    conversation_id   TEXT,
    parent_session_id TEXT,
    boundary_reason   TEXT,
    model             TEXT,
    provider          TEXT,
    platform          TEXT,
    context_length    INTEGER,
    engine_version    TEXT,
    started_at        REAL NOT NULL,
    ended_at          REAL,
    start_count       INTEGER NOT NULL DEFAULT 1,
    turn_count        INTEGER NOT NULL DEFAULT 0,
    api_call_count    INTEGER NOT NULL DEFAULT 0,
    message_count     INTEGER,
    source            TEXT NOT NULL DEFAULT 'live_plugin',
    UNIQUE (hermes_home, session_id)
);

CREATE TABLE IF NOT EXISTS turns (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    session_row         INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    seq                 INTEGER NOT NULL,
    ts                  REAL NOT NULL,
    turn_id             TEXT,
    task_id             TEXT,
    api_call_count      INTEGER NOT NULL DEFAULT 0,
    message_count       INTEGER NOT NULL DEFAULT 0,
    interrupted         INTEGER NOT NULL DEFAULT 0,
    failed              INTEGER NOT NULL DEFAULT 0,
    turn_exit_reason    TEXT,
    prompt_tokens       INTEGER NOT NULL DEFAULT 0,
    cached_tokens       INTEGER NOT NULL DEFAULT 0,
    completion_tokens   INTEGER NOT NULL DEFAULT 0,
    total_tokens        INTEGER NOT NULL DEFAULT 0,
    tool_call_count     INTEGER NOT NULL DEFAULT 0,
    tool_hashes         TEXT NOT NULL DEFAULT '[]',
    sequence_hash       TEXT,
    repeated_calls      INTEGER NOT NULL DEFAULT 0,
    max_consecutive_run INTEGER NOT NULL DEFAULT 0,
    sequence_repeated   INTEGER NOT NULL DEFAULT 0,
    loop_warning        TEXT
);
CREATE INDEX IF NOT EXISTS idx_turns_session  ON turns(session_row, seq);
CREATE INDEX IF NOT EXISTS idx_turns_sequence ON turns(session_row, sequence_hash);

CREATE TABLE IF NOT EXISTS api_calls (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    session_row      INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    seq              INTEGER NOT NULL,
    ts               REAL NOT NULL,
    latency_ms       REAL,
    request_messages INTEGER,
    usage_available  INTEGER NOT NULL DEFAULT 1,
    prompt_tokens    INTEGER NOT NULL DEFAULT 0,
    cached_tokens    INTEGER NOT NULL DEFAULT 0,
    cache_hit_ratio  REAL NOT NULL DEFAULT 0,
    input_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens     INTEGER NOT NULL DEFAULT 0,
    turn_row         INTEGER REFERENCES turns(id) ON DELETE SET NULL,
    source           TEXT NOT NULL DEFAULT 'live_plugin'
);
CREATE INDEX IF NOT EXISTS idx_api_calls_session ON api_calls(session_row, seq);

CREATE TABLE IF NOT EXISTS compactions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_row   INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    attempt_id    TEXT NOT NULL,
    trigger       TEXT,
    approx_tokens INTEGER,
    focus_topic   TEXT,
    message_count INTEGER,
    started_at    REAL NOT NULL,
    ended_at      REAL,
    committed     INTEGER,
    UNIQUE (session_row, attempt_id)
);

CREATE TABLE IF NOT EXISTS loop_warnings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_row INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    turn_row    INTEGER REFERENCES turns(id) ON DELETE CASCADE,
    kind        TEXT NOT NULL,
    detail      TEXT NOT NULL DEFAULT '{}',
    ts          REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_warnings_session ON loop_warnings(session_row, id);

CREATE TABLE IF NOT EXISTS guardrail_interventions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_row INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    turn_row    INTEGER REFERENCES turns(id) ON DELETE CASCADE,
    kind        TEXT NOT NULL,
    detail      TEXT NOT NULL DEFAULT '',
    message     TEXT NOT NULL,
    ts          REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_guardrail_session ON guardrail_interventions(session_row, id);

CREATE TABLE IF NOT EXISTS context_packs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_row     INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    fingerprint     TEXT NOT NULL,
    prefix_tokens   INTEGER NOT NULL,
    dynamic_tokens  INTEGER NOT NULL,
    budget_tokens   INTEGER NOT NULL,
    selected_count  INTEGER NOT NULL,
    dropped_count   INTEGER NOT NULL,
    method          TEXT NOT NULL,
    guardrail_kind  TEXT,
    latency_ms      REAL,
    ts              REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_packs_session ON context_packs(session_row, id);

CREATE TABLE IF NOT EXISTS pack_events (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id            TEXT NOT NULL,
    ts                    REAL NOT NULL,
    prefix_hash           TEXT NOT NULL DEFAULT '',
    prefix_stable         INTEGER NOT NULL DEFAULT 1,
    repacked              INTEGER NOT NULL DEFAULT 0,
    prefix_tokens         INTEGER NOT NULL DEFAULT 0,
    suffix_tokens         INTEGER NOT NULL DEFAULT 0,
    budget_tokens         INTEGER NOT NULL DEFAULT 0,
    selected_blocks       INTEGER NOT NULL DEFAULT 0,
    dropped_blocks        INTEGER NOT NULL DEFAULT 0,
    dead_ends_pruned      INTEGER NOT NULL DEFAULT 0,
    tokens_pruned         INTEGER NOT NULL DEFAULT 0,
    guardrail_triggered   INTEGER NOT NULL DEFAULT 0,
    pack_ms               REAL,
    fallback_passthrough  INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_pack_events_session ON pack_events(session_id, id);

CREATE TABLE IF NOT EXISTS retrieval_events (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id        TEXT NOT NULL,
    ts                REAL NOT NULL,
    query_preview     TEXT NOT NULL DEFAULT '',
    mode              TEXT NOT NULL DEFAULT 'hybrid',
    hits_count        INTEGER NOT NULL DEFAULT 0,
    top_score         REAL,
    latency_ms        REAL,
    top_sources_json  TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_retrieval_events_session ON retrieval_events(session_id, id);
"""


def usage_tokens(usage: Mapping[str, Any] | None) -> dict[str, int]:
    """Coerce a Hermes usage mapping into the canonical int buckets (missing/invalid -> 0)."""
    out = {key: 0 for key in USAGE_INT_KEYS}
    if not isinstance(usage, Mapping):
        return out
    for key in USAGE_INT_KEYS:
        for source in _ALIASES.get(key, (key,)):
            value = usage.get(source)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            out[key] = max(0, int(value))
            break
    return out


def _now(now: float | None) -> float:
    return time.time() if now is None else float(now)


def _opt_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


class TelemetryStore:
    """Append-mostly SQLite telemetry store. Thread-safe within a process; WAL for cross-process."""

    def __init__(self, db_path: str | Path | None = None, *, read_only: bool = False, timeout: float = 5.0):
        self.db_path = Path(db_path) if db_path is not None else default_db_path()
        self.read_only = read_only
        self._timeout = timeout
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        if read_only:
            if not self.db_path.exists():
                raise FileNotFoundError(f"telemetry db not found: {self.db_path}")
            self._conn = self._connect(read_only=True)
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                self._ensure()

    # -- connection -----------------------------------------------------------------------

    def _connect(self, *, read_only: bool) -> sqlite3.Connection:
        if read_only:
            uri = self.db_path.resolve().as_uri() + "?mode=ro"
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False, timeout=self._timeout, isolation_level=None)
        else:
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=self._timeout, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure(self) -> sqlite3.Connection:
        """Open (or reopen after ``close()``) and bring the schema up to date. Caller holds the lock."""
        if self._conn is not None:
            return self._conn
        conn = self._connect(read_only=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(DDL)
        # the additive IF NOT EXISTS DDL above has brought any older DB to the current schema; columns added after a
        # table was first created need an explicit ALTER (additive, idempotent, data-preserving)
        for table, column, definition in COLUMN_MIGRATIONS:
            if column not in {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('schema_version', ?)", (str(SCHEMA_VERSION),))
        self._conn = conn
        return conn

    def set_meta(self, key: str, value: str) -> None:
        self._ensure_writable()
        with self._lock:
            self._ensure().execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", (key, value))

    def session_sources(self, hermes_home: str | None = None) -> dict[str, str]:
        """``{session_id: source}`` for session rows — under ``hermes_home``, or across every home when it is ``None``.

        Tolerates a pre-schema-4 DB opened read-only (no ``source`` column yet): every row there is plugin-written, i.e. ``live_plugin``.
        """
        with self._lock:
            conn = self._ensure()
            has_source = "source" in {row[1] for row in conn.execute("PRAGMA table_info(sessions)")}
            where, params = ("", ()) if hermes_home is None else (" WHERE hermes_home = ?", (hermes_home,))
            if not has_source:
                return {row["session_id"]: SOURCE_LIVE for row in conn.execute(f"SELECT session_id FROM sessions{where}", params)}
            return {row["session_id"]: row["source"] for row in conn.execute(f"SELECT session_id, source FROM sessions{where}", params)}

    def record_imported_session(self, *, hermes_home: str, session_id: str, model: str | None, platform: str | None,
                                started_at: float, ended_at: float | None, message_count: int, tool_calls: int,
                                api_calls: int, prompt_tokens: int, cached_tokens: int, completion_tokens: int,
                                reasoning_tokens: int, cache_write_tokens: int) -> bool:
        """Insert one historical session (source ``hermes_history``) with a single aggregate ``api_calls`` row.

        Idempotent: an existing row for ``(hermes_home, session_id)`` — live or already imported — is left untouched
        (returns ``False``). Never overwrites live per-call telemetry recorded by the plugin.
        """
        self._ensure_writable()
        with self._lock:
            conn = self._ensure()
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO sessions(hermes_home, session_id, model, platform, engine_version, started_at, ended_at,
                                               turn_count, api_call_count, message_count, source)
                VALUES (?, ?, ?, ?, 'hermes_history', ?, ?, ?, ?, ?, ?)
                """,
                (hermes_home, session_id, model, platform, float(started_at), ended_at, int(message_count), int(api_calls),
                 int(message_count), SOURCE_HISTORY),
            )
            if cur.rowcount == 0:
                return False
            session_row = int(cur.lastrowid)
            total = prompt_tokens + completion_tokens
            ratio = cached_tokens / prompt_tokens if prompt_tokens > 0 else 0.0
            conn.execute(
                """
                INSERT INTO api_calls(session_row, seq, ts, request_messages, usage_available, prompt_tokens, cached_tokens,
                                      cache_hit_ratio, input_tokens, completion_tokens, cache_write_tokens, reasoning_tokens,
                                      total_tokens, source)
                VALUES (?, 1, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (session_row, float(started_at), int(message_count), int(prompt_tokens), int(cached_tokens), ratio,
                 max(0, prompt_tokens - cached_tokens), int(completion_tokens), int(cache_write_tokens), int(reasoning_tokens),
                 int(total), SOURCE_HISTORY),
            )
            return True

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> "TelemetryStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _write(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Cursor:
        self._ensure_writable()
        with self._lock:
            return self._ensure().execute(sql, params)

    def _ensure_writable(self) -> None:
        if self.read_only:
            raise RuntimeError("telemetry store opened read-only")

    def _read(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._ensure().execute(sql, params).fetchall()

    # -- sessions -------------------------------------------------------------------------

    def upsert_session(
        self, *, hermes_home: str, session_id: str, conversation_id: str | None = None,
        parent_session_id: str | None = None, boundary_reason: str | None = None,
        model: str | None = None, provider: str | None = None, platform: str | None = None,
        context_length: int | None = None, engine_version: str | None = None, now: float | None = None,
    ) -> int:
        """Insert or bump (``start_count``) the session row; returns its integer id."""
        self._ensure_writable()
        ts = _now(now)
        with self._lock:
            conn = self._ensure()
            conn.execute(
                """
                INSERT INTO sessions(hermes_home, session_id, conversation_id, parent_session_id,
                                      boundary_reason, model, provider, platform, context_length,
                                      engine_version, started_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(hermes_home, session_id) DO UPDATE SET
                    start_count         = sessions.start_count + 1,
                    conversation_id     = COALESCE(excluded.conversation_id, sessions.conversation_id),
                    parent_session_id   = COALESCE(excluded.parent_session_id, sessions.parent_session_id),
                    boundary_reason     = excluded.boundary_reason,
                    model               = COALESCE(excluded.model, sessions.model),
                    provider            = COALESCE(excluded.provider, sessions.provider),
                    platform            = COALESCE(excluded.platform, sessions.platform),
                    context_length      = COALESCE(excluded.context_length, sessions.context_length),
                    engine_version      = COALESCE(excluded.engine_version, sessions.engine_version)
                """,
                (hermes_home, session_id, conversation_id, parent_session_id, boundary_reason, model,
                 provider, platform, context_length, engine_version, ts),
            )
            row = conn.execute(
                "SELECT id FROM sessions WHERE hermes_home = ? AND session_id = ?", (hermes_home, session_id)
            ).fetchone()
            return int(row[0])

    def end_session(self, session_row: int, *, message_count: int | None = None, now: float | None = None) -> None:
        self._write(
            "UPDATE sessions SET ended_at = ?, message_count = COALESCE(?, message_count) WHERE id = ?",
            (_now(now), message_count, session_row),
        )

    def session_rows(self, *, limit: int | None = None) -> list[sqlite3.Row]:
        sql = "SELECT * FROM sessions ORDER BY COALESCE(ended_at, started_at) DESC, id DESC"
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        return self._read(sql)

    def get_session(self, session_row: int) -> sqlite3.Row | None:
        rows = self._read("SELECT * FROM sessions WHERE id = ?", (session_row,))
        return rows[0] if rows else None

    # -- api calls ------------------------------------------------------------------------

    def record_api_call(
        self, session_row: int, *, usage: Mapping[str, Any] | None = None, usage_available: bool = True,
        latency_ms: float | None = None, request_messages: int | None = None, now: float | None = None,
    ) -> int:
        """Append one provider-response row. ``usage`` is the Hermes ``usage_dict`` (or ``{}``)."""
        self._ensure_writable()
        tokens = usage_tokens(usage)
        ratio = tokens["cached_tokens"] / tokens["prompt_tokens"] if tokens["prompt_tokens"] > 0 else 0.0
        with self._lock:
            conn = self._ensure()
            seq = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM api_calls WHERE session_row = ?", (session_row,)
            ).fetchone()[0]
            cur = conn.execute(
                """
                INSERT INTO api_calls(session_row, seq, ts, latency_ms, request_messages, usage_available,
                                      prompt_tokens, cached_tokens, cache_hit_ratio, input_tokens,
                                      completion_tokens, cache_write_tokens, reasoning_tokens, total_tokens)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (session_row, seq, _now(now), latency_ms, request_messages, int(bool(usage_available)),
                 tokens["prompt_tokens"], tokens["cached_tokens"], ratio, tokens["input_tokens"],
                 tokens["completion_tokens"], tokens["cache_write_tokens"], tokens["reasoning_tokens"],
                 tokens["total_tokens"]),
            )
            conn.execute("UPDATE sessions SET api_call_count = api_call_count + 1 WHERE id = ?", (session_row,))
            return int(cur.lastrowid)

    def stamp_turn_on_api_calls(self, session_row: int, turn_row: int, count: int) -> int:
        """Attach the last ``count`` unstamped API calls of the session to a finalized turn."""
        if count <= 0:
            return 0
        cur = self._write(
            """
            UPDATE api_calls SET turn_row = ?
            WHERE id IN (SELECT id FROM api_calls
                         WHERE session_row = ? AND turn_row IS NULL
                         ORDER BY seq DESC LIMIT ?)
            """,
            (turn_row, session_row, int(count)),
        )
        return int(cur.rowcount)

    def api_calls_for(self, session_row: int) -> list[sqlite3.Row]:
        return self._read("SELECT * FROM api_calls WHERE session_row = ? ORDER BY seq", (session_row,))

    # -- turns / loop warnings --------------------------------------------------------------

    def record_turn(
        self, session_row: int, *, seq: int, analysis: SequenceAnalysis,
        usage: Mapping[str, Any] | None = None, turn_id: str | None = None, task_id: str | None = None,
        api_call_count: int = 0, message_count: int = 0, interrupted: bool = False, failed: bool = False,
        turn_exit_reason: str | None = None, now: float | None = None,
    ) -> int:
        """Record a finalized turn with its tool-call analysis; emits ``loop_warnings`` rows.

        ``sequence_repeated`` is set when an earlier turn of the same session produced the identical
        ordered tool-call sequence (>= ``MIN_SEQUENCE_LEN`` calls).
        """
        self._ensure_writable()
        ts = _now(now)
        tokens = usage_tokens(usage)
        kinds = list(analysis.warning_kinds)
        details = {kind: detail for kind, detail in analysis.warnings}
        with self._lock:
            conn = self._ensure()
            sequence_repeated = 0
            if analysis.sequence_hash and analysis.tool_call_count >= MIN_SEQUENCE_LEN:
                sequence_repeated = int(conn.execute(
                    "SELECT COUNT(*) FROM turns WHERE session_row = ? AND sequence_hash = ? AND tool_call_count >= ?",
                    (session_row, analysis.sequence_hash, MIN_SEQUENCE_LEN),
                ).fetchone()[0])
            if sequence_repeated:
                kinds.append(WARNING_SEQUENCE_REPEAT)
                details[WARNING_SEQUENCE_REPEAT] = canonical_json({
                    "sequence_hash": analysis.sequence_hash, "earlier_turns": sequence_repeated,
                    "tool_calls": analysis.tool_call_count,
                })
            cur = conn.execute(
                """
                INSERT INTO turns(session_row, seq, ts, turn_id, task_id, api_call_count, message_count,
                                  interrupted, failed, turn_exit_reason, prompt_tokens, cached_tokens,
                                  completion_tokens, total_tokens, tool_call_count, tool_hashes, sequence_hash,
                                  repeated_calls, max_consecutive_run, sequence_repeated, loop_warning)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (session_row, seq, ts, turn_id, task_id, int(api_call_count), int(message_count),
                 int(bool(interrupted)), int(bool(failed)), turn_exit_reason, tokens["prompt_tokens"],
                 tokens["cached_tokens"], tokens["completion_tokens"], tokens["total_tokens"],
                 analysis.tool_call_count, canonical_json(list(analysis.hashes)), analysis.sequence_hash,
                 analysis.repeated_calls, analysis.max_consecutive_run, sequence_repeated,
                 ",".join(kinds) if kinds else None),
            )
            turn_row = int(cur.lastrowid)
            conn.execute("UPDATE sessions SET turn_count = turn_count + 1 WHERE id = ?", (session_row,))
            for kind in kinds:
                conn.execute(
                    "INSERT INTO loop_warnings(session_row, turn_row, kind, detail, ts) VALUES (?, ?, ?, ?, ?)",
                    (session_row, turn_row, kind, details[kind], ts),
                )
            return turn_row

    def turns_for(self, session_row: int) -> list[sqlite3.Row]:
        return self._read("SELECT * FROM turns WHERE session_row = ? ORDER BY seq", (session_row,))

    def warnings_for(self, session_row: int) -> list[sqlite3.Row]:
        return self._read("SELECT * FROM loop_warnings WHERE session_row = ? ORDER BY id", (session_row,))

    # -- phase 3: guardrail interventions + context packs ---------------------------------------

    def record_guardrail_intervention(
        self, session_row: int, *, kind: str, detail: str = "", message: str = "",
        turn_row: int | None = None, now: float | None = None,
    ) -> int:
        """One row per loop-guardrail steering message injected into a request."""
        cursor = self._write(
            "INSERT INTO guardrail_interventions(session_row, turn_row, kind, detail, message, ts) VALUES (?, ?, ?, ?, ?, ?)",
            (session_row, turn_row, kind, detail or "", message or "", _now(now)),
        )
        return int(cursor.lastrowid or 0)

    def record_context_pack(
        self, session_row: int, *, fingerprint: str, prefix_tokens: int, dynamic_tokens: int, budget_tokens: int,
        selected_count: int, dropped_count: int, method: str, guardrail_kind: str | None = None,
        latency_ms: float | None = None, now: float | None = None,
    ) -> int:
        """One row per ``select_context`` that changed the request (Zone A fingerprint + Zone B outcome)."""
        cursor = self._write(
            "INSERT INTO context_packs(session_row, fingerprint, prefix_tokens, dynamic_tokens, budget_tokens, "
            "selected_count, dropped_count, method, guardrail_kind, latency_ms, ts) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (session_row, fingerprint, int(prefix_tokens), int(dynamic_tokens), int(budget_tokens), int(selected_count),
             int(dropped_count), method, guardrail_kind, latency_ms, _now(now)),
        )
        return int(cursor.lastrowid or 0)

    def guardrail_rows(self, session_row: int) -> list[sqlite3.Row]:
        return self._read("SELECT * FROM guardrail_interventions WHERE session_row = ? ORDER BY id", (session_row,))

    def pack_rows(self, session_row: int) -> list[sqlite3.Row]:
        return self._read("SELECT * FROM context_packs WHERE session_row = ? ORDER BY id", (session_row,))

    # -- observability events (one row per select_context call / per retrieval; fail-safe by the callers) ------

    def record_pack_event(
        self, session_id: str, *, ts: float | None = None, prefix_hash: str = "", prefix_stable: bool = True,
        repacked: bool = False, prefix_tokens: int = 0, suffix_tokens: int = 0, budget_tokens: int = 0,
        selected_blocks: int = 0, dropped_blocks: int = 0, dead_ends_pruned: int = 0, tokens_pruned: int = 0,
        guardrail_triggered: bool = False, pack_ms: float | None = None, fallback_passthrough: bool = False,
    ) -> int:
        """One lightweight row per ``select_context`` call (written even when the request is left untouched)."""
        cursor = self._write(
            "INSERT INTO pack_events(session_id, ts, prefix_hash, prefix_stable, repacked, prefix_tokens, suffix_tokens, "
            "budget_tokens, selected_blocks, dropped_blocks, dead_ends_pruned, tokens_pruned, guardrail_triggered, pack_ms, "
            "fallback_passthrough) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (session_id, _now(ts), prefix_hash[:12], int(prefix_stable), int(repacked), int(prefix_tokens), int(suffix_tokens),
             int(budget_tokens), int(selected_blocks), int(dropped_blocks), int(dead_ends_pruned), int(tokens_pruned),
             int(guardrail_triggered), pack_ms, int(fallback_passthrough)),
        )
        return int(cursor.lastrowid or 0)

    def record_retrieval_event(
        self, session_id: str, *, query_preview: str = "", mode: str = "hybrid", hits_count: int = 0,
        top_score: float | None = None, latency_ms: float | None = None, top_sources: Sequence[Mapping[str, Any]] = (),
        ts: float | None = None,
    ) -> int:
        """One row per memory retrieval (prefetch or ``cache_memory_search``); ``top_sources`` = [{source, score}]."""
        cursor = self._write(
            "INSERT INTO retrieval_events(session_id, ts, query_preview, mode, hits_count, top_score, latency_ms, top_sources_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (session_id, _now(ts), " ".join((query_preview or "").split())[:120], mode, int(hits_count),
             None if top_score is None else float(top_score), latency_ms, json.dumps(list(top_sources), default=str)),
        )
        return int(cursor.lastrowid or 0)

    def pack_event_rows(self, session_id: str | None = None, *, limit: int = 200) -> list[sqlite3.Row]:
        if session_id is None:
            return self._read("SELECT * FROM pack_events ORDER BY id DESC LIMIT ?", (int(limit),))
        return self._read("SELECT * FROM pack_events WHERE session_id = ? ORDER BY id DESC LIMIT ?", (session_id, int(limit)))

    def retrieval_event_rows(self, session_id: str | None = None, *, limit: int = 200) -> list[sqlite3.Row]:
        if session_id is None:
            return self._read("SELECT * FROM retrieval_events ORDER BY id DESC LIMIT ?", (int(limit),))
        return self._read("SELECT * FROM retrieval_events WHERE session_id = ? ORDER BY id DESC LIMIT ?", (session_id, int(limit)))

    # -- compactions ----------------------------------------------------------------------

    def record_compaction_started(
        self, session_row: int, *, attempt_id: str, trigger: str | None = None,
        approx_tokens: int | None = None, focus_topic: str | None = None,
        message_count: int | None = None, now: float | None = None,
    ) -> None:
        self._write(
            "INSERT OR IGNORE INTO compactions(session_row, attempt_id, trigger, approx_tokens, focus_topic, "
            "message_count, started_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (session_row, attempt_id, trigger, _opt_int(approx_tokens), focus_topic, _opt_int(message_count), _now(now)),
        )

    def record_compaction_ended(self, session_row: int, *, attempt_id: str, committed: bool, now: float | None = None) -> None:
        self._ensure_writable()
        ts = _now(now)
        with self._lock:
            conn = self._ensure()
            conn.execute(
                "INSERT OR IGNORE INTO compactions(session_row, attempt_id, started_at) VALUES (?, ?, ?)",
                (session_row, attempt_id, ts),
            )
            conn.execute(
                "UPDATE compactions SET ended_at = ?, committed = ? WHERE session_row = ? AND attempt_id = ?",
                (ts, int(bool(committed)), session_row, attempt_id),
            )

    def compaction_count(self, session_row: int) -> int:
        return int(self._read("SELECT COUNT(*) FROM compactions WHERE session_row = ?", (session_row,))[0][0])

    # -- aggregated reads -----------------------------------------------------------------

    def counts(self) -> dict[str, int]:
        rows = self._read(
            "SELECT (SELECT COUNT(*) FROM sessions) AS sessions, (SELECT COUNT(*) FROM api_calls) AS api_calls, "
            "(SELECT COUNT(*) FROM turns) AS turns, (SELECT COUNT(*) FROM loop_warnings) AS loop_warnings, "
            "(SELECT COUNT(*) FROM compactions) AS compactions"
        )
        return {key: int(rows[0][key]) for key in rows[0].keys()}

    def session_metrics(self, session_row: int) -> SessionMetrics:
        session = self.get_session(session_row)
        if session is None:
            raise KeyError(f"no session row {session_row}")
        return session_metrics(
            session, self.api_calls_for(session_row), self.turns_for(session_row),
            compactions=self.compaction_count(session_row),
        )

    def all_session_metrics(self, *, limit: int | None = None) -> tuple[list[SessionMetrics], SessionMetrics]:
        """Per-session metrics (newest first) plus an exact aggregate over every API call."""
        metrics: list[SessionMetrics] = []
        latencies: list[float | None] = []
        for session in self.session_rows(limit=limit):
            row_id = int(session["id"])
            calls = self.api_calls_for(row_id)
            latencies.extend(call["latency_ms"] for call in calls)
            metrics.append(session_metrics(
                session, calls, self.turns_for(row_id), compactions=self.compaction_count(row_id),
            ))
        return metrics, aggregate(metrics, latencies=latencies)
