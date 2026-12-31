"""Zero-dependency live observability HUD (``cache-aware-context dashboard``).

Standard library only: ``ThreadingHTTPServer`` bound strictly to loopback, SQLite opened **read-only**
(``file:…?mode=ro`` + ``query_only``), JSON snapshots and Server-Sent Events.

- ``GET /``             the single-file dark HUD (``static/index.html``)
- ``GET /api/snapshot`` JSON: sessions, aggregate KPIs, recent api_calls / pack_events / loop_warnings /
                        retrieval_events / guardrail rows, memory index stats
- ``GET /api/stream``   ``text/event-stream``: a snapshot every time ``PRAGMA data_version`` or the row
                        counts of either DB change (checked each second), heartbeat every 15 s

Either DB may be missing (fresh install): the snapshot says so and the UI shows the activation banner.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sqlite3
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..paths import default_db_path
from ..retrieval.hybrid import default_memory_db_path
from ..telemetry.analyzer import percentile, session_metrics

STATIC_DIR = Path(__file__).resolve().parent / "static"
CACHE_READ_PRICE_RATIO = 5.4     # GLM cache-read ~ 1/5.4 of the uncached input price
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
DEFAULT_PORT = 8765
EVENT_TABLES = ("pack_events", "retrieval_events", "loop_warnings", "guardrail_interventions", "api_calls")


# -- read-only SQLite access -----------------------------------------------------------------------

def open_readonly(path: str | Path | None) -> sqlite3.Connection | None:
    """Open ``path`` strictly read-only (URI ``mode=ro`` + ``query_only``); None when it does not exist."""
    if path is None:
        return None
    path = Path(path)
    if not path.exists():
        return None
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    return conn


def _rows(conn: sqlite3.Connection | None, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
    if conn is None:
        return []
    try:
        return [dict(row) for row in conn.execute(sql, params).fetchall()]
    except sqlite3.Error:
        return []


def _scalar(conn: sqlite3.Connection | None, sql: str, default: Any = None, params: tuple = ()) -> Any:
    if conn is None:
        return default
    try:
        row = conn.execute(sql, params).fetchone()
        return row[0] if row is not None and row[0] is not None else default
    except sqlite3.Error:
        return default


def _data_version(conn: sqlite3.Connection | None) -> int:
    return int(_scalar(conn, "PRAGMA data_version", 0) or 0)


def _row_counts(conn: sqlite3.Connection | None) -> dict[str, int]:
    return {table: int(_scalar(conn, f"SELECT COUNT(*) FROM {table}", 0) or 0) for table in EVENT_TABLES}


# -- snapshot ----------------------------------------------------------------------------------------

def _session_metrics_row(session: dict[str, Any], conn: sqlite3.Connection) -> dict[str, Any]:
    calls = _rows(conn, "SELECT * FROM api_calls WHERE session_row = ?", (session["id"],))
    turns = _rows(conn, "SELECT * FROM turns WHERE session_row = ?", (session["id"],))
    compactions = int(_scalar(conn, "SELECT COUNT(*) FROM compactions WHERE session_row = ?", 0, (session["id"],)) or 0)
    try:
        metrics = session_metrics(session, calls, turns, compactions=compactions)
    except Exception:  # defensive: a malformed row must never break the HUD
        metrics = None
    out = {k: session.get(k) for k in ("id", "session_id", "model", "platform", "engine_version", "started_at", "ended_at", "turn_count", "api_call_count")}
    if metrics is not None:
        out.update({k: getattr(metrics, k, None) for k in (
            "prompt_tokens", "cached_tokens", "uncached_input_tokens", "completion_tokens", "cache_hit_ratio",
            "p50_latency_ms", "p95_latency_ms", "tool_call_count", "repeated_calls", "tool_repetition_rate", "warning_turns")})
    return out


def telemetry_snapshot(telemetry_db: str | Path | None, *, limit: int = 100) -> dict[str, Any]:
    telemetry_db = Path(telemetry_db) if telemetry_db else default_db_path()
    conn = open_readonly(telemetry_db)
    base: dict[str, Any] = {"db": str(telemetry_db), "exists": conn is not None}
    if conn is None:
        base.update(schema_version=None, data_version=0, counts={t: 0 for t in EVENT_TABLES}, sessions=[], api_calls=[],
                    pack_events=[], loop_warnings=[], retrieval_events=[], context_packs=[], guardrail_interventions=[])
        return base
    try:
        sessions = _rows(conn, "SELECT * FROM sessions ORDER BY started_at DESC LIMIT 20")
        base.update(
            schema_version=_scalar(conn, "SELECT value FROM meta WHERE key = 'schema_version'"),
            data_version=_data_version(conn),
            counts=_row_counts(conn),
            sessions=[_session_metrics_row(s, conn) for s in sessions],
            api_calls=_rows(conn, "SELECT a.id, a.seq, a.ts, a.latency_ms, a.prompt_tokens, a.cached_tokens, a.cache_hit_ratio, "
                                  "a.input_tokens, a.completion_tokens, a.reasoning_tokens, s.session_id FROM api_calls a "
                                  "LEFT JOIN sessions s ON s.id = a.session_row ORDER BY a.id DESC LIMIT ?", (limit,)),
            pack_events=_rows(conn, "SELECT * FROM pack_events ORDER BY id DESC LIMIT ?", (limit,)),
            loop_warnings=_rows(conn, "SELECT w.id, w.kind, w.detail, w.ts, s.session_id FROM loop_warnings w "
                                      "LEFT JOIN sessions s ON s.id = w.session_row ORDER BY w.id DESC LIMIT ?", (limit,)),
            retrieval_events=_rows(conn, "SELECT * FROM retrieval_events ORDER BY id DESC LIMIT ?", (limit,)),
            context_packs=_rows(conn, "SELECT p.*, s.session_id FROM context_packs p LEFT JOIN sessions s ON s.id = p.session_row ORDER BY p.id DESC LIMIT 50"),
            guardrail_interventions=_rows(conn, "SELECT g.id, g.kind, g.detail, g.ts, s.session_id FROM guardrail_interventions g "
                                                "LEFT JOIN sessions s ON s.id = g.session_row ORDER BY g.id DESC LIMIT ?", (limit,)),
        )
    finally:
        conn.close()
    return base


def memory_snapshot(memory_db: str | Path | None) -> dict[str, Any]:
    memory_db = Path(memory_db) if memory_db else default_memory_db_path()
    conn = open_readonly(memory_db)
    out: dict[str, Any] = {"db": str(memory_db), "exists": conn is not None}
    if conn is None:
        return out
    try:
        chunks = int(_scalar(conn, "SELECT COUNT(*) FROM chunks", 0) or 0)
        vectors = int(_scalar(conn, "SELECT COUNT(*) FROM vectors", 0) or 0)
        dim = int(_scalar(conn, "SELECT value FROM engine_meta WHERE key = 'dim'", 0) or 0)
        int8_bytes = vectors * (dim + 8) if dim else 0      # int8 codes + float32 scale + float32 norm per vector
        float32_bytes = vectors * dim * 4 if dim else 0
        out.update(
            exists=True, chunks=chunks, vectors=vectors, dim=dim or None,
            embedder=_scalar(conn, "SELECT value FROM engine_meta WHERE key = 'embedder'"),
            sources={row["source"]: row["n"] for row in _rows(conn, "SELECT source, COUNT(*) AS n FROM chunks GROUP BY source")},
            bm25_docs=int(_scalar(conn, "SELECT COUNT(*) FROM bm25_docs", 0) or 0),
            int8_mb=round(int8_bytes / 1e6, 6), float32_mb=round(float32_bytes / 1e6, 6),
            ratio=round(float32_bytes / int8_bytes, 3) if int8_bytes else None,
            data_version=_data_version(conn),
        )
    finally:
        conn.close()
    return out


def _percentiles(values: list[float | None]) -> tuple[float | None, float | None]:
    return percentile(values, 50), percentile(values, 95)


def build_kpis(telemetry: dict[str, Any], memory: dict[str, Any]) -> dict[str, Any]:
    calls = telemetry.get("api_calls", [])
    packs = telemetry.get("pack_events", [])
    prompt = sum(int(c.get("prompt_tokens") or 0) for c in calls)
    cached = sum(int(c.get("cached_tokens") or 0) for c in calls)
    uncached = sum(int(c.get("input_tokens") or 0) for c in calls)
    cost_engine = uncached + cached / CACHE_READ_PRICE_RATIO
    cost_naive = float(prompt)
    pack_ms = [c.get("pack_ms") for c in packs if c.get("pack_ms") is not None]
    p50, p95 = _percentiles(pack_ms)
    stable = [int(p.get("prefix_stable") or 0) for p in packs]
    latest = packs[0] if packs else None
    if latest is None:
        active = {"engine_status": "PASS-THROUGH", "prefix_hash": "", "prefix_tokens": 0, "suffix_tokens": 0, "budget_tokens": 0,
                  "selected_blocks": 0, "dropped_blocks": 0, "session_id": None, "ts": None, "pack_ms": None, "repacked": False}
    else:
        status = "PASS-THROUGH" if latest.get("fallback_passthrough") or not latest.get("prefix_hash") else (
            "REPACKED" if latest.get("repacked") else "LOCKED PREFIX")
        active = {"engine_status": status, "prefix_hash": latest.get("prefix_hash") or "", "prefix_tokens": latest.get("prefix_tokens") or 0,
                  "suffix_tokens": latest.get("suffix_tokens") or 0, "budget_tokens": latest.get("budget_tokens") or 0,
                  "selected_blocks": latest.get("selected_blocks") or 0, "dropped_blocks": latest.get("dropped_blocks") or 0,
                  "session_id": latest.get("session_id"), "ts": latest.get("ts"), "pack_ms": latest.get("pack_ms"), "repacked": bool(latest.get("repacked"))}
    return {
        "api_calls": len(calls),
        "prompt_tokens": prompt, "cached_tokens": cached, "uncached_tokens": uncached,
        "cache_hit_pct": round(100.0 * cached / prompt, 2) if prompt else 0.0,
        "tokens_saved": cached,
        "cost_engine": round(cost_engine, 1), "cost_naive": round(cost_naive, 1),
        "cost_saving_pct": round(100.0 * (1.0 - cost_engine / cost_naive), 2) if cost_naive else 0.0,
        "pack_events": len(packs), "pack_p50_ms": None if p50 is None else round(p50, 3), "pack_p95_ms": None if p95 is None else round(p95, 3),
        "prefix_stability_pct": round(100.0 * sum(stable) / len(stable), 2) if stable else None,
        "dead_ends_pruned": sum(int(p.get("dead_ends_pruned") or 0) for p in packs),
        "dead_ends_tokens_pruned": sum(int(p.get("tokens_pruned") or 0) for p in packs),
        "guardrail_alerts": len(telemetry.get("guardrail_interventions", [])),
        "loop_warnings": len(telemetry.get("loop_warnings", [])),
        "memory_chunks": memory.get("chunks", 0), "memory_int8_mb": memory.get("int8_mb"), "memory_float32_mb": memory.get("float32_mb"),
        "active": active,
        "empty_state": not calls and not packs,
    }


def build_snapshot(telemetry_db: str | Path | None = None, memory_db: str | Path | None = None, *, limit: int = 100) -> dict[str, Any]:
    telemetry = telemetry_snapshot(telemetry_db, limit=limit)
    memory = memory_snapshot(memory_db)
    sessions = telemetry.get("sessions", [])
    latencies = [c.get("latency_ms") for c in telemetry.get("api_calls", [])]
    p50, p95 = _percentiles(latencies)
    return {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "telemetry": telemetry, "memory": memory,
        "kpis": build_kpis(telemetry, memory),
        "summary": {
            "sessions": len(sessions),
            "active_sessions": sum(1 for s in sessions if not s.get("ended_at")),
            "turns": sum(int(s.get("turn_count") or 0) for s in sessions),
            "p50_latency_ms": p50, "p95_latency_ms": p95,
        },
    }


def change_key(telemetry_db: str | Path | None, memory_db: str | Path | None) -> tuple:
    """Cheap fingerprint of both DBs: data_version + row counts (what the HUD displays)."""
    telemetry_db = Path(telemetry_db) if telemetry_db else default_db_path()
    memory_db = Path(memory_db) if memory_db else default_memory_db_path()
    conn = open_readonly(telemetry_db)
    try:
        key = (str(telemetry_db), _data_version(conn), tuple(sorted(_row_counts(conn).items())))
    finally:
        if conn is not None:
            conn.close()
    conn = open_readonly(memory_db)
    try:
        key += (str(memory_db), _data_version(conn), int(_scalar(conn, "SELECT COUNT(*) FROM chunks", 0) or 0))
    finally:
        if conn is not None:
            conn.close()
    return key


# -- HTTP --------------------------------------------------------------------------------------------

class DashboardRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: "DashboardServer"

    def log_message(self, format: str, *args: Any) -> None:  # keep the console quiet
        return

    def do_GET(self) -> None:  # noqa: N802 (stdlib naming)
        path = self.path.split("?", 1)[0]
        if path == "/":
            self._send(self.server.index_html.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/api/snapshot":
            self._send_json(self.server.snapshot())
        elif path == "/api/stream":
            self._stream()
        elif path == "/healthz":
            self._send_json({"ok": True})
        else:
            self._send(b"not found", "text/plain; charset=utf-8", status=404)

    def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload: Any, status: int = 200) -> None:
        self._send(json.dumps(payload, default=str).encode("utf-8"), "application/json; charset=utf-8", status)

    def _stream(self) -> None:
        """SSE: a snapshot whenever the DBs change (checked each second), heartbeat every 15 s."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        last_key = None
        last_heartbeat = time.monotonic()
        try:
            while not self.wfile.closed:
                key = self.server.change_key()
                if key != last_key:
                    last_key = key
                    payload = json.dumps(self.server.snapshot(), default=str)
                    self.wfile.write(f"event: snapshot\ndata: {payload}\n\n".encode("utf-8"))
                    self.wfile.flush()
                if time.monotonic() - last_heartbeat >= self.server.heartbeat_s:
                    last_heartbeat = time.monotonic()
                    self.wfile.write(b": heartbeat\n\n")
                    self.wfile.flush()
                time.sleep(self.server.interval_s)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return


class DashboardServer(ThreadingHTTPServer):
    """Loopback-only HUD server. Refuses to bind to any non-loopback address."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, host: str = "127.0.0.1", port: int = DEFAULT_PORT, *, telemetry_db: str | Path | None = None,
                 memory_db: str | Path | None = None, interval_s: float = 1.0, heartbeat_s: float = 15.0):
        if host not in LOOPBACK_HOSTS:
            raise ValueError(f"refusing to bind to non-loopback address {host!r}; the HUD is local-only (127.0.0.1)")
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise FileNotFoundError(f"HUD asset missing: {index_file}")
        self.telemetry_db = Path(telemetry_db) if telemetry_db else default_db_path()
        self.memory_db = Path(memory_db) if memory_db else default_memory_db_path()
        self.interval_s = float(interval_s)
        self.heartbeat_s = float(heartbeat_s)
        self.index_html = index_file.read_text(encoding="utf-8")
        self._lock = threading.Lock()
        super().__init__((host, int(port)), DashboardRequestHandler)

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{'127.0.0.1' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}/"

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return build_snapshot(self.telemetry_db, self.memory_db)

    def change_key(self) -> tuple:
        return change_key(self.telemetry_db, self.memory_db)


def serve(port: int = DEFAULT_PORT, *, host: str = "127.0.0.1", telemetry_db: str | Path | None = None,
          memory_db: str | Path | None = None, open_browser: bool = False) -> DashboardServer:
    """Bind the HUD (does not block). Call ``serve_forever()`` yourself or use :func:`run`."""
    server = DashboardServer(host, port, telemetry_db=telemetry_db, memory_db=memory_db)
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(server.url)).start()
    return server


def run(port: int = DEFAULT_PORT, *, host: str = "127.0.0.1", telemetry_db: str | Path | None = None,
        memory_db: str | Path | None = None, open_browser: bool = False, stream: Any = sys.stdout) -> int:
    """Blocking entry point (``cache-aware-context dashboard``); Ctrl+C shuts down cleanly."""
    try:
        server = serve(port, host=host, telemetry_db=telemetry_db, memory_db=memory_db, open_browser=open_browser)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Cache-Aware Context HUD  ->  {server.url}   (loopback only; Ctrl+C to stop)", file=stream)
    print(f"  telemetry: {server.telemetry_db}{'  (missing)' if not server.telemetry_db.exists() else ''}", file=stream)
    print(f"  memory:    {server.memory_db}{'  (missing)' if not server.memory_db.exists() else ''}", file=stream)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\nshutting down…", file=stream)
    finally:
        server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cache-aware-context-dashboard", description="Local-only live HUD")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--db", help="telemetry DB path")
    parser.add_argument("--memory-db", help="memory DB path")
    parser.add_argument("--open", action="store_true", help="open the browser")
    args = parser.parse_args(argv)
    return run(args.port, host=args.host, telemetry_db=args.db, memory_db=args.memory_db, open_browser=args.open)


if __name__ == "__main__":
    sys.exit(main())
