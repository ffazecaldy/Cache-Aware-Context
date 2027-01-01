"""Zero-dependency live observability HUD and local control center (``cache-aware-context dashboard``).

Standard library only: ``ThreadingHTTPServer`` bound strictly to loopback, SQLite opened **read-only**
(``file:…?mode=ro`` + ``query_only``), JSON snapshots, Server-Sent Events, and a small authenticated
control surface.

Security model
- Bind: ``127.0.0.1`` only (the constructor refuses any other host).
- CSRF: a random per-process token (``secrets.token_urlsafe(24)``) injected into the served HTML; every
  ``POST`` must carry it in ``X-HUD-Token``.
- Loopback checks: the ``Host`` header must be a loopback name; an ``Origin`` header, when present, must be a
  loopback origin. Anything else is ``403 Forbidden``.
- Every state-changing call goes through the resolved ``hermes`` executable with ``shell=False`` and a timeout,
  and the engine / provider values are checked against strict allowlists before anything is executed.
- Reads of ``config.yaml`` are read-only and best-effort (a tiny line parser for the two keys we show).

Endpoints: ``GET /`` · ``GET /api/snapshot`` · ``GET /api/stream`` (SSE) · ``GET /api/health`` ·
``GET /api/control/status`` · ``POST /api/shutdown`` · ``POST /api/control/mode`` · ``POST /api/control/restart-gateway``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import secrets
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from collections.abc import Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .. import _native
from ..paths import default_db_path
from ..retrieval.embedder import HashedNgramEmbedder
from ..retrieval.hybrid import MODES, HybridEngine, default_memory_db_path
from ..telemetry.analyzer import percentile, session_metrics

STATIC_DIR = Path(__file__).resolve().parent / "static"
CACHE_READ_PRICE_RATIO = 5.4     # GLM cache-read ~ 1/5.4 of the uncached input price
# Published GLM-5.4 reference rates (USD per million tokens) — used only for the HUD's "est. @ GLM-5.4 rates" sub-label.
GLM_RATES_USD_PER_M = {"uncached_input": 1.40, "cached_input": 0.26, "output": 4.40}
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
DEFAULT_PORT = 8765
EVENT_TABLES = ("pack_events", "retrieval_events", "loop_warnings", "guardrail_interventions", "api_calls")
APP_ID = "cache-aware-context-hud"
TOKEN_PLACEHOLDER = "{{HUD_TOKEN}}"
ALLOWED_ENGINES = ("cache-aware-context", "cache-aware-telemetry", "compressor")
ALLOWED_MEMORY_PROVIDERS = ("cache-aware-memory", "none")
CONTROL_TARGETS = {"context.engine": ALLOWED_ENGINES, "memory.provider": ALLOWED_MEMORY_PROVIDERS}
HERMES_TIMEOUT_S = 15.0
RESTART_TIMEOUT_S = 20.0
STREAM_INTERVAL_DEFAULT_S = 1.0
STREAM_INTERVAL_MIN_S = 0.5
STREAM_INTERVAL_MAX_S = 10.0
MEMORY_SEARCH_MAX_K = 25
MEMORY_SEARCH_MAX_QUERY = 500
#: URL name -> (file name, content type). The only static files the HUD ever serves besides ``index.html``.
ASSET_ALLOWLIST = {
    "app-icon.ico": ("app-icon.ico", "image/x-icon"),
    "app-icon.png": ("app-icon.png", "image/png"),
    "three.min.js": ("vendor/three.min.js", "text/javascript; charset=utf-8"),   # vendored three.js r160 (MIT), offline HUD
}
#: Metrics-only JSON written by the external audit benchmarks (never datasets); served to the HUD's audit panel.
AUDIT_FILES = {"external_ir": "external_ir.json", "replay": "replay.json"}


class HermesCliUnavailable(RuntimeError):
    """The ``hermes`` executable is not on PATH."""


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

def _api_call_row(row: sqlite3.Row) -> dict[str, Any]:
    """Snapshot shape of one API call: ``uncached_tokens`` is an alias of the store's ``input_tokens`` bucket, ``source`` tells
    live plugin rows (``live_plugin``) from imported history aggregates (``hermes_history``)."""
    out = dict(row)
    out["uncached_tokens"] = int(out.get("input_tokens") or 0)
    out["source"] = out.get("source") or "live_plugin"
    return out


def _session_metrics_row(session: dict[str, Any], conn: sqlite3.Connection) -> dict[str, Any]:
    calls = _rows(conn, "SELECT * FROM api_calls WHERE session_row = ?", (session["id"],))
    turns = _rows(conn, "SELECT * FROM turns WHERE session_row = ?", (session["id"],))
    compactions = int(_scalar(conn, "SELECT COUNT(*) FROM compactions WHERE session_row = ?", 0, (session["id"],)) or 0)
    try:
        metrics = session_metrics(session, calls, turns, compactions=compactions)
    except Exception:  # defensive: a malformed row must never break the HUD
        metrics = None
    out = {k: session.get(k) for k in ("id", "session_id", "model", "platform", "engine_version", "started_at", "ended_at", "turn_count", "api_call_count", "source")}
    out["source"] = out.get("source") or "live_plugin"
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
            # ordered by time (not id): imported history is inserted last but happened earlier, so recent live calls stay in the window
            api_calls=[_api_call_row(r) for r in _rows(conn, "SELECT a.id, a.seq, a.ts, a.latency_ms, a.prompt_tokens, a.cached_tokens, a.cache_hit_ratio, "
                                  "a.input_tokens, a.completion_tokens, a.reasoning_tokens, a.request_messages, a.source, s.session_id, s.model FROM api_calls a "
                                  "LEFT JOIN sessions s ON s.id = a.session_row ORDER BY a.ts DESC, a.id DESC LIMIT ?", (limit,))],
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
    cache_misses = sum(1 for c in calls if c.get("prompt_tokens") and 100.0 * int(c.get("cached_tokens") or 0) / int(c["prompt_tokens"]) < 50.0)
    api_p50, api_p95 = _percentiles([c.get("latency_ms") for c in calls])
    completion = sum(int(c.get("completion_tokens") or 0) for c in calls)
    rates = GLM_RATES_USD_PER_M
    usd_engine = (uncached * rates["uncached_input"] + cached * rates["cached_input"] + completion * rates["output"]) / 1e6
    usd_naive = (prompt * rates["uncached_input"] + completion * rates["output"]) / 1e6
    # one source of truth for "X% saved": the same USD model shown in the pill and the subline (never a second, diverging formula)
    saving_pct = round(100.0 * (1.0 - usd_engine / usd_naive), 2) if usd_naive else 0.0
    return {
        "api_calls": len(calls),
        "prompt_tokens": prompt, "cached_tokens": cached, "uncached_tokens": uncached, "completion_tokens": completion,
        "cache_hit_pct": round(100.0 * cached / prompt, 2) if prompt else 0.0,
        "tokens_saved": cached,
        "cache_misses": cache_misses,
        "cost_engine": round(cost_engine, 1), "cost_naive": round(cost_naive, 1),   # legacy token units (cached read = 1/5.4)
        "cost_saving_pct": saving_pct,
        "usd_engine": round(usd_engine, 6), "usd_naive": round(usd_naive, 6),
        "usd_saved": round(usd_naive - usd_engine, 6), "usd_rates": {"label": "est. @ GLM-5.4 rates", **rates},
        "pack_events": len(packs), "pack_p50_ms": None if p50 is None else round(p50, 3), "pack_p95_ms": None if p95 is None else round(p95, 3),
        "api_p50_ms": None if api_p50 is None else round(api_p50, 3), "api_p95_ms": None if api_p95 is None else round(api_p95, 3),
        "overhead_pct": (round(100.0 * p50 / api_p50, 3) if (p50 is not None and api_p50) else None),
        "active_blocks": int(active.get("dropped_blocks") or 0),
        "sessions_live": sum(1 for s in telemetry.get("sessions", []) if (s.get("source") or "live_plugin") == "live_plugin"),
        "sessions_history": sum(1 for s in telemetry.get("sessions", []) if s.get("source") == "hermes_history"),
        "prefix_stability_pct": round(100.0 * sum(stable) / len(stable), 2) if stable else None,
        "dead_ends_pruned": sum(int(p.get("dead_ends_pruned") or 0) for p in packs),
        "dead_ends_tokens_pruned": sum(int(p.get("tokens_pruned") or 0) for p in packs),
        "guardrail_alerts": len(telemetry.get("guardrail_interventions", [])),
        "loop_warnings": len(telemetry.get("loop_warnings", [])),
        "memory_chunks": memory.get("chunks", 0), "memory_int8_mb": memory.get("int8_mb"), "memory_float32_mb": memory.get("float32_mb"),
        "active": active,
        "empty_state": not calls and not packs,
    }


def build_snapshot(telemetry_db: str | Path | None = None, memory_db: str | Path | None = None, *, limit: int = 100,
                   include_control: bool = False, config_path: str | Path | None = None) -> dict[str, Any]:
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
        "control": control_status(memory_db, config_path) if include_control else None,
    }


def parse_interval(query: str | None) -> float:
    """``?interval=<seconds>`` for the SSE stream, clamped to [0.5, 10.0] (default 1.0; garbage -> default)."""
    if not query:
        return STREAM_INTERVAL_DEFAULT_S
    values = parse_qs(query).get("interval")
    if not values:
        return STREAM_INTERVAL_DEFAULT_S
    try:
        value = float(values[0])
    except ValueError:
        return STREAM_INTERVAL_DEFAULT_S
    if value != value:  # NaN
        return STREAM_INTERVAL_DEFAULT_S
    return min(STREAM_INTERVAL_MAX_S, max(STREAM_INTERVAL_MIN_S, value))


# -- static assets (strict allowlist, no path traversal) --------------------------------------------------

def _repo_dirs() -> list[Path]:
    """The repository root(s) this package may read docs from: found upward from the package dir, then the cwd."""
    dirs = [parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file()]
    dirs.append(Path.cwd())
    return dirs


def resolve_asset(name: str) -> Path | None:
    """Locate an allowlisted asset: ``<repo>/docs/assets`` found upward from the package, else ``<cwd>/docs/assets``;
    vendored static files (``vendor/…``) resolve inside the package's own static dir."""
    if name not in ASSET_ALLOWLIST:
        return None
    file_name = ASSET_ALLOWLIST[name][0]
    if file_name.startswith("vendor/"):
        path = STATIC_DIR / file_name
        return path if path.is_file() else None
    candidates: list[Path] = [root / "docs" / "assets" / file_name for root in _repo_dirs()]
    return next((path for path in candidates if path.is_file()), None)


def audit_summary() -> dict[str, Any]:
    """Metrics-only external audit summary (``docs/audit/*.json``): what the HUD's audit panel shows."""
    out: dict[str, Any] = {"available": False}
    for key, file_name in AUDIT_FILES.items():
        for root in _repo_dirs():
            path = root / "docs" / "audit" / file_name
            if path.is_file():
                try:
                    out[key] = json.loads(path.read_text(encoding="utf-8"))
                    out["available"] = True
                except (OSError, ValueError):
                    pass
                break
    return out


# -- read-only hybrid memory search (HUD "Live Index Search") ---------------------------------------------

class MemorySearcher:
    """Search ``memory.db`` strictly read-only with the real hybrid engine (same scoring as the provider).

    One ``HybridEngine(read_only=True)`` is cached and reloaded whenever ``PRAGMA data_version`` moves (indexing
    in another process), and dropped when the file disappears — no restarts, no writes, no network.
    """

    def __init__(self, memory_db: str | Path | None):
        self.memory_db = Path(memory_db) if memory_db else default_memory_db_path()
        self._engine: HybridEngine | None = None
        self._version: int | None = None
        self._local_embedder = True
        self._lock = threading.Lock()

    def _drop(self) -> None:
        if self._engine is not None:
            try:
                self._engine.close()
            except Exception:
                pass
        self._engine, self._version = None, None

    def _engine_for(self) -> HybridEngine | None:
        with self._lock:
            if not self.memory_db.exists():
                self._drop()
                return None
            if self._engine is None:
                meta = memory_snapshot(self.memory_db)
                dim = int(meta.get("dim") or 384)
                self._local_embedder = meta.get("embedder") in (None, "hashed-ngram")
                try:
                    self._engine = HybridEngine(self.memory_db, embedder=HashedNgramEmbedder(dim), read_only=True)
                    self._version = int(self._engine._conn.execute("PRAGMA data_version").fetchone()[0])
                except (FileNotFoundError, sqlite3.Error, ValueError):
                    self._drop()
                    return None
            version = int(self._engine._conn.execute("PRAGMA data_version").fetchone()[0])
            if version != self._version:
                self._engine.reload()
                self._version = version
            return self._engine

    def search(self, query: str, *, mode: str = "hybrid", k: int = 10) -> dict[str, Any]:
        """JSON-ready result: ``{exists, chunks, mode, k, latency_ms, results:[{path, lines, score, ranks, breakdown, text}]}``."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}, got {mode!r}")
        k = max(1, min(int(k), MEMORY_SEARCH_MAX_K))
        query = " ".join((query or "").split())[:MEMORY_SEARCH_MAX_QUERY]
        engine = self._engine_for()
        if engine is None or not engine.stats()["chunks"]:
            return {"exists": engine is not None, "chunks": 0 if engine is None else engine.stats()["chunks"], "mode": mode, "k": k,
                    "latency_ms": 0.0, "results": [],
                    "note": "memory.db is empty — Run: cache-aware-context index <path>  (or enable memory.provider cache-aware-memory and chat)"}
        if mode in ("hybrid", "vector") and not self._local_embedder:
            raise ValueError("vector search needs a local embedder; this index was built with an API embedder (use mode=bm25)")
        if not query:
            return {"exists": True, "chunks": engine.stats()["chunks"], "mode": mode, "k": k, "latency_ms": 0.0, "results": []}
        started = time.perf_counter()
        hits = engine.search(query, k, mode=mode)
        latency_ms = (time.perf_counter() - started) * 1000.0
        results = []
        for hit in hits:
            weights = {name: (1.0 / (engine.rrf_k + rank) if rank else 0.0) for name, rank in hit.ranks.items()}
            total = sum(weights.values()) or 1.0
            results.append({
                "path": hit.chunk.path, "start_line": hit.chunk.start_line, "end_line": hit.chunk.end_line,
                "kind": hit.chunk.kind, "heading": hit.chunk.heading, "score": round(hit.score, 6), "ranks": dict(hit.ranks),
                "breakdown": {name: round(w / total, 4) for name, w in weights.items()},
                "text": hit.chunk.text[:600] + ("…" if len(hit.chunk.text) > 600 else ""),
            })
        return {"exists": True, "chunks": engine.stats()["chunks"], "mode": mode, "k": k, "latency_ms": round(latency_ms, 3),
                "backend": _native.active_backend(), "default_mode": engine.default_mode, "query": query, "results": results}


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


# -- Hermes control plane (allowlisted, shell=False, read-only config) ---------------------------------

def resolve_hermes_cli() -> str | None:
    """Absolute path of the ``hermes`` executable on PATH (``.cmd``/``.exe`` on Windows), else None."""
    return shutil.which("hermes")


def run_hermes(args: Sequence[str], *, timeout: float) -> subprocess.CompletedProcess:
    """Run ``hermes <args>`` without a shell, capturing output. Raises :class:`HermesCliUnavailable`."""
    executable = resolve_hermes_cli()
    if not executable:
        raise HermesCliUnavailable("hermes CLI not found on PATH")
    return subprocess.run([executable, *args], shell=False, timeout=timeout, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def _hermes_home() -> Path:
    from ..plugin.deploy import resolve_hermes_home  # local import keeps the dashboard import graph small
    return resolve_hermes_home()


def read_config_modes(config_path: str | Path | None = None) -> dict[str, Any]:
    """Best-effort read of ``context.engine`` and ``memory.provider`` from ``config.yaml`` (read-only, no YAML dep)."""
    path = Path(config_path) if config_path else _hermes_home() / "config.yaml"
    out: dict[str, Any] = {"config_path": str(path), "exists": path.exists(), "context_engine": None, "memory_provider": None}
    if not path.exists():
        return out
    section: str | None = None
    try:
        for raw in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            line = raw.split("#", 1)[0].rstrip()
            if not line.strip():
                continue
            top = re.match(r"^([A-Za-z_][\w-]*):\s*$", line)
            if top:
                section = top.group(1)
                continue
            child = re.match(r"^\s+([A-Za-z_][\w-]*):\s*(.*?)\s*$", line)
            if child and section == "context" and child.group(1) == "engine" and out["context_engine"] is None:
                out["context_engine"] = child.group(2).strip("'\"") or None
            elif child and section == "memory" and child.group(1) == "provider" and out["memory_provider"] is None:
                out["memory_provider"] = child.group(2).strip("'\"") or None
    except OSError:
        pass
    return out


def control_status(memory_db: str | Path | None = None, config_path: str | Path | None = None) -> dict[str, Any]:
    """Current engine / provider (from config), whether the hermes CLI is reachable, memory index stats and DB sources."""
    modes = read_config_modes(config_path)
    try:
        cli = resolve_hermes_cli()
    except Exception:  # defensive
        cli = None
    home = _hermes_home()
    history_db = Path(home) / "state.db"
    return {
        **modes,
        "hermes_cli": cli,
        "native_backend": _native.active_backend(),
        "native_version": _native.native_version(),
        "hermes_home": str(home),
        "allowed": {target: list(values) for target, values in CONTROL_TARGETS.items()},
        "memory": memory_snapshot(memory_db),
        "restart_hint": "Config changes apply only after a gateway restart and a NEW chat (engines are chosen per agent build).",
        # read-only sources shown in the control drawer
        "sources": {
            "history_db": str(history_db), "history_exists": history_db.is_file(),
            "history_hint": "Past Hermes sessions are imported read-only (mode=ro) and never leave this machine." if history_db.is_file()
                            else "$HERMES_HOME/state.db not found — nothing to import yet.",
        },
    }


def switch_mode(target: str, value: str, *, runner=None, timeout: float = HERMES_TIMEOUT_S) -> dict[str, Any]:
    """``hermes config set <target> <value>`` — strict allowlist on both; never a shell."""
    allowed = CONTROL_TARGETS.get(target)
    if allowed is None:
        raise ValueError(f"unknown control target {target!r}")
    if value not in allowed:
        raise ValueError(f"{target} must be one of {', '.join(allowed)} (got {value!r})")
    run = runner or run_hermes
    try:
        proc = run(["config", "set", target, value], timeout=timeout)
    except HermesCliUnavailable as exc:
        return {"ok": False, "error": str(exc), "status": 503}
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"hermes config set timed out after {timeout:g}s", "status": 504}
    ok = proc.returncode == 0
    return {"ok": ok, "target": target, "value": value, "returncode": proc.returncode,
            "stdout": (proc.stdout or "").strip()[-2000:], "stderr": (proc.stderr or "").strip()[-2000:],
            "restart_required": True, "status": 200 if ok else 502}


def restart_gateway(*, runner=None, timeout: float = RESTART_TIMEOUT_S) -> dict[str, Any]:
    """``hermes gateway restart`` without a shell; reports stdout/stderr for the toast."""
    run = runner or run_hermes
    try:
        proc = run(["gateway", "restart"], timeout=timeout)
    except HermesCliUnavailable as exc:
        return {"ok": False, "error": str(exc), "status": 503}
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"hermes gateway restart timed out after {timeout:g}s (it may still be restarting)",
                "status": 504}
    ok = proc.returncode == 0
    return {"ok": ok, "returncode": proc.returncode, "stdout": (proc.stdout or "").strip()[-4000:],
            "stderr": (proc.stderr or "").strip()[-4000:], "status": 200 if ok else 502}


# -- single instance + silent-start logging ---------------------------------------------------------

def health_payload() -> dict[str, Any]:
    return {"ok": True, "app": APP_ID}


def probe_health(port: int, host: str = "127.0.0.1", *, timeout: float = 0.6) -> str:
    """``"running"`` if our HUD already listens there, ``"foreign"`` if something else does, ``"free"`` otherwise."""
    url = f"http://{host}:{int(port)}/api/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            try:
                payload = json.loads(response.read().decode("utf-8"))
            except ValueError:
                return "foreign"
            return "running" if isinstance(payload, dict) and payload.get("app") == APP_ID and payload.get("ok") is True else "foreign"
    except urllib.error.HTTPError:
        return "foreign"
    except (urllib.error.URLError, OSError, ValueError):
        return "free"


def hud_log_path() -> Path:
    """``%LOCALAPPDATA%\\cache-aware-context\\hud.log`` (next to the telemetry DB; outside any synced repo)."""
    return default_db_path().parent / "hud.log"


def write_startup_error(text: str) -> Path | None:
    """Append an uncaught startup error to ``hud.log`` (for ``pythonw.exe`` launches without a console)."""
    try:
        path = hud_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"{dt.datetime.now().isoformat(timespec='seconds')}  {text.rstrip()}\n")
        return path
    except OSError:
        return None


def _console_available() -> bool:
    return sys.stdout is not None and sys.stderr is not None


# -- HTTP --------------------------------------------------------------------------------------------

class DashboardRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: "DashboardServer"

    def log_message(self, format: str, *args: Any) -> None:  # keep the console quiet
        return

    # -- routing ---------------------------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 (stdlib naming)
        path, _, query = self.path.partition("?")
        if path == "/":
            self._send(self.server.render_index().encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/api/snapshot":
            self._snapshot_with_etag(self.headers.get("If-None-Match"))
        elif path == "/api/stream":
            self._stream(parse_interval(query))
        elif path in ("/healthz", "/api/health"):
            self._send_json(health_payload(), no_store=True)
        elif path == "/api/control/status":
            self._send_json(self.server.control_status())
        elif path == "/api/memory/search":
            self._memory_search(parse_qs(query))
        elif path == "/favicon.ico":
            self._asset("app-icon.ico")
        elif path.startswith("/assets/"):
            self._asset(path[len("/assets/"):])
        elif path.startswith("/vendor/"):
            self._asset(path[len("/vendor/"):])
        elif path == "/api/audit/summary":
            self._send_json({"ok": True, **audit_summary()})
        else:
            self._send(b"not found", "text/plain; charset=utf-8", status=404)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        allowed, reason = self._authorize()
        if not allowed:
            # drain the request body first: closing a socket with unread data makes Windows emit an RST and the
            # client then sees ConnectionAbortedError instead of our clean 403
            self._read_json()
            self._send_json({"ok": False, "error": reason}, status=403)
            return
        body = self._read_json()
        try:
            if path == "/api/shutdown":
                self.server.request_shutdown()
                self._send_json({"ok": True, "status": "shutting_down"})
            elif path == "/api/control/mode":
                result = switch_mode(str(body.get("target", "")), str(body.get("value", "")))
                self._send_json(result, status=int(result.get("status", 200)))
            elif path == "/api/control/restart-gateway":
                result = restart_gateway()
                self._send_json(result, status=int(result.get("status", 200)))
            elif path == "/api/control/import-hermes":
                result = self.server.run_import(include_memory=bool(body.get("include_memory", False)), dry_run=bool(body.get("dry_run", False)))
                self._send_json(result, status=int(result.get("status", 200)))
            else:
                self._send_json({"ok": False, "error": "not found"}, status=404)
        except ValueError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=400)

    # -- authorization ---------------------------------------------------------------------------

    def _authorize(self) -> tuple[bool, str]:
        host = (self.headers.get("Host") or "").strip()
        hostname = urlparse("//" + host).hostname if host else ""
        if hostname not in LOOPBACK_HOSTS:
            return False, "Host header is not loopback"
        origin = (self.headers.get("Origin") or "").strip()
        if origin:
            parsed = urlparse(origin)
            if parsed.scheme not in ("http", "https") or parsed.hostname not in LOOPBACK_HOSTS:
                return False, "Origin is not loopback"
        if (self.headers.get("X-HUD-Token") or "") != self.server.token:
            return False, "missing or invalid X-HUD-Token"
        return True, ""

    def _read_json(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        raw = self.rfile.read(length) if length > 0 else b""
        try:
            payload = json.loads(raw.decode("utf-8")) if raw else {}
        except ValueError:
            payload = {}
        return payload if isinstance(payload, dict) else {}

    # -- responses -------------------------------------------------------------------------------

    def _asset(self, name: str) -> None:
        """Serve one allowlisted static file; anything else (traversal, unknown names) is 404."""
        file_name, content_type = ASSET_ALLOWLIST.get(name, (None, None))
        path = resolve_asset(name) if file_name else None
        if path is None:
            self._send(b"not found", "text/plain; charset=utf-8", status=404)
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "public, max-age=86400")  # vendored files change only with a release
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _memory_search(self, params: dict[str, list[str]]) -> None:
        query = (params.get("q") or [""])[0]
        mode = (params.get("mode") or ["hybrid"])[0]
        try:
            k = int((params.get("k") or ["10"])[0])
        except ValueError:
            k = 10
        try:
            result = self.server.searcher.search(query, mode=mode, k=k)
        except ValueError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=400)
            return
        except Exception as exc:  # the HUD must never 500 on a malformed index
            self._send_json({"ok": False, "error": f"memory search failed: {exc}"}, status=500)
            return
        self._send_json({"ok": True, **result})

    def _send(self, body: bytes, content_type: str, status: int = 200, no_store: bool = True) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store" if no_store else "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload: Any, status: int = 200, no_store: bool = True) -> None:
        self._send(json.dumps(payload, default=str).encode("utf-8"), "application/json; charset=utf-8", status, no_store)

    def _snapshot_with_etag(self, if_none_match: str | None) -> None:
        """Versioned snapshot: the cheap change key decides, the (cached) ETag makes an unchanged DB a bodiless 304."""
        etag, body = self.server.snapshot_versioned()
        if if_none_match and etag in {tag.strip() for tag in if_none_match.split(",")}:
            self.send_response(304)
            self.send_header("ETag", etag)
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("ETag", etag)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def _stream(self, interval_s: float = STREAM_INTERVAL_DEFAULT_S) -> None:
        """SSE: a snapshot whenever either DB changes (checked every ``interval_s``, clamped server-side), heartbeat every 15 s,
        clean close on shutdown. Both DBs are re-probed each tick, so a DB created or migrated while the HUD runs shows up
        without a restart."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        last_key = None
        last_heartbeat = time.monotonic()
        try:
            while not self.server.shutting_down and not self.wfile.closed:
                key = self.server.change_key()
                if key != last_key:
                    last_key = key
                    _, payload = self.server.snapshot_versioned()   # serialised once per change, shared with GET
                    self.wfile.write(b"event: snapshot\ndata: " + payload + b"\n\n")
                    self.wfile.flush()
                if time.monotonic() - last_heartbeat >= self.server.heartbeat_s:
                    last_heartbeat = time.monotonic()
                    self.wfile.write(b": heartbeat\n\n")
                    self.wfile.flush()
                time.sleep(interval_s)
            self.wfile.write(b"event: shutdown\ndata: {\"status\": \"shutting_down\"}\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return


class DashboardServer(ThreadingHTTPServer):
    """Loopback-only HUD server with a per-process CSRF token. Refuses to bind to any non-loopback address."""

    # Windows: SO_REUSEADDR would let a second HUD bind the SAME port silently, so it stays off there
    # (a listening socket rebinds fine after TIME_WAIT on Windows); POSIX keeps it to survive TIME_WAIT.
    allow_reuse_address = sys.platform != "win32"
    daemon_threads = True

    def __init__(self, host: str = "127.0.0.1", port: int = DEFAULT_PORT, *, telemetry_db: str | Path | None = None,
                 memory_db: str | Path | None = None, interval_s: float = 1.0, heartbeat_s: float = 15.0,
                 config_path: str | Path | None = None):
        if host not in LOOPBACK_HOSTS:
            raise ValueError(f"refusing to bind to non-loopback address {host!r}; the HUD is local-only (127.0.0.1)")
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise FileNotFoundError(f"HUD asset missing: {index_file}")
        self.telemetry_db = Path(telemetry_db) if telemetry_db else default_db_path()
        self.memory_db = Path(memory_db) if memory_db else default_memory_db_path()
        self.config_path = Path(config_path) if config_path else None
        self.interval_s = float(interval_s)
        self.heartbeat_s = float(heartbeat_s)
        self.index_template = index_file.read_text(encoding="utf-8")
        self.token = secrets.token_urlsafe(24)
        self.shutting_down = False
        self.searcher = MemorySearcher(self.memory_db)
        self._lock = threading.Lock()
        super().__init__((host, int(port)), DashboardRequestHandler)

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{'127.0.0.1' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}/"

    def render_index(self) -> str:
        """The HUD page with this process's CSRF token injected (the token never appears in any JSON API)."""
        return self.index_template.replace(TOKEN_PLACEHOLDER, self.token)

    def snapshot(self) -> dict[str, Any]:
        """Full snapshot (unconditional) — kept for the CLI/tests."""
        with self._lock:
            return build_snapshot(self.telemetry_db, self.memory_db, include_control=True, config_path=self.config_path)

    def snapshot_versioned(self) -> tuple[str, bytes]:
        """``(etag, json_bytes)`` for the CURRENT change key. The key (two PRAGMA-based probes) is read first; the snapshot
        is built and serialised only when the key changed, so an idle DB costs no JSON work on either GET or SSE."""
        with self._lock:
            key = self.change_key()
            cached = getattr(self, "_snapshot_cache", None)
            if cached is not None and cached[0] == key:
                return cached[1], cached[2]
            payload = json.dumps(build_snapshot(self.telemetry_db, self.memory_db, include_control=True, config_path=self.config_path),
                                 default=str).encode("utf-8")
            etag = '"' + hashlib.sha256(repr(key).encode("utf-8")).hexdigest()[:24] + '"'
            self._snapshot_cache = (key, etag, payload)
            return etag, payload

    def control_status(self) -> dict[str, Any]:
        with self._lock:
            return control_status(self.memory_db, self.config_path)

    def run_import(self, *, include_memory: bool = False, dry_run: bool = False) -> dict[str, Any]:
        """Read-only import of past Hermes sessions (``$HERMES_HOME/state.db``) into the HUD's telemetry DB. Counts only."""
        from ..telemetry.hermes_importer import HermesHistoryError, HermesHistoryImporter

        hermes_db = Path(self.config_path).parent / "state.db" if self.config_path else None
        try:
            importer = HermesHistoryImporter(hermes_db, self.telemetry_db, self.memory_db)
            report = importer.run(include_memory=include_memory, dry_run=dry_run)
        except HermesHistoryError as exc:
            return {"ok": False, "status": 409, "error": str(exc)}
        return {"ok": True, "status": 200, "report": report.as_dict()}

    def change_key(self) -> tuple:
        return change_key(self.telemetry_db, self.memory_db)

    def request_shutdown(self) -> None:
        """Stop SSE loops, then stop the accept loop and release the port from a helper thread.

        The handler must answer ``200`` first, so the stop runs elsewhere; ``server_close()`` is idempotent,
        so a host that also closes (``run()``'s ``finally``) is harmless — and a host that forgets still
        frees the port instead of leaving a bound-but-not-accepting socket behind.
        """
        self.shutting_down = True

        def _stop() -> None:
            try:
                self.shutdown()
            finally:
                self.server_close()
        threading.Thread(target=_stop, daemon=True).start()


def serve(port: int = DEFAULT_PORT, *, host: str = "127.0.0.1", telemetry_db: str | Path | None = None,
          memory_db: str | Path | None = None, open_browser: bool = False, config_path: str | Path | None = None) -> DashboardServer:
    """Bind the HUD (does not block; no single-instance probe — use :func:`run` for the CLI entry point)."""
    server = DashboardServer(host, port, telemetry_db=telemetry_db, memory_db=memory_db, config_path=config_path)
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(server.url)).start()
    return server


def run(port: int = DEFAULT_PORT, *, host: str = "127.0.0.1", telemetry_db: str | Path | None = None,
        memory_db: str | Path | None = None, open_browser: bool = False, stream: Any = sys.stdout,
        opener=None, probe=None) -> int:
    """Blocking entry point (``cache-aware-context dashboard``); single-instance, clean Ctrl+C, silent-start log.

    If our HUD already listens on ``host:port`` the browser is opened on it and ``0`` is returned without binding;
    if a *different* process owns the port nothing is opened and ``1`` is returned.
    """
    open_url = opener or webbrowser.open
    state = (probe or probe_health)(port, host)
    if state == "running":
        url = f"http://{host}:{int(port)}/"
        print(f"HUD already running -> {url}", file=stream)
        open_url(url)
        return 0
    if state == "foreign":
        message = f"port {port} on {host} is used by another application; choose another --port"
        print(f"error: {message}", file=sys.stderr)
        return 1
    try:
        server = serve(port, host=host, telemetry_db=telemetry_db, memory_db=memory_db, open_browser=open_browser, config_path=None)
    except (ValueError, OSError) as exc:
        message = f"cannot start the HUD on {host}:{port}: {exc}"
        if _console_available():
            print(f"error: {message}", file=sys.stderr)
        else:
            write_startup_error(message)
        return 1
    if _console_available():
        print(f"Cache-Aware Context HUD  ->  {server.url}   (loopback only; Ctrl+C or the Power Off button stops it)", file=stream)
        print(f"  telemetry: {server.telemetry_db}{'  (missing)' if not server.telemetry_db.exists() else ''}", file=stream)
        print(f"  memory:    {server.memory_db}{'  (missing)' if not server.memory_db.exists() else ''}", file=stream)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        if _console_available():
            print("\nshutting down…", file=stream)
    except Exception as exc:  # uncaught error: pythonw.exe has no console -> hud.log
        if not _console_available():
            write_startup_error(f"Unhandled server error: {exc!r}")
        raise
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
