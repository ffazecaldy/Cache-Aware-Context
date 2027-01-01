"""Live HUD: event persistence + backward-compatible migration, snapshot on missing/empty/seeded DBs,
loopback-only bind, strictly read-only SQLite, SSE push-on-change, CLI ``watch``."""

from __future__ import annotations

import json
import sqlite3
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager

import pytest

from cache_aware_context.cli import main as cli_main
from cache_aware_context.cli import render_watch_frame
from cache_aware_context.dashboard import DashboardServer, build_snapshot, change_key, open_readonly, serve
from cache_aware_context.dashboard import server as srv
from cache_aware_context.plugin.cache_aware_engine import CacheAwareContextEngine, _message_cost
from cache_aware_context.plugin.memory_provider import CacheAwareMemoryProvider
from cache_aware_context.retrieval.embedder import HashedNgramEmbedder
from cache_aware_context.retrieval.hybrid import HybridEngine
from cache_aware_context.telemetry.loopguard import analyze_sequence, tool_call_hash
from cache_aware_context.telemetry.store import SCHEMA_VERSION, TelemetryStore
from conftest import hermes_usage
from test_cache_aware_engine import dead_end_request


def _seed(tmp_path):
    db = tmp_path / "telemetry.db"
    with TelemetryStore(db) as s:
        row = s.upsert_session(hermes_home="h", session_id="sess-A", model="glm-5.4", platform="cli", now=1.0)
        for i in range(3):
            s.record_api_call(row, usage=hermes_usage(prompt=1000 + i * 100, cached=900, input_=100 + i * 100), latency_ms=120.0 + i, now=1.0 + i)
        s.record_turn(row, seq=1, analysis=analyze_sequence([tool_call_hash({"function": {"name": "t", "arguments": "{}"}})] * 3),
                      usage=hermes_usage(), api_call_count=3)
        s.record_pack_event("sess-A", prefix_hash="abcdef1234567890", prefix_stable=True, repacked=False, prefix_tokens=100, suffix_tokens=900,
                            budget_tokens=1000, selected_blocks=9, dropped_blocks=1, dead_ends_pruned=1, tokens_pruned=50, pack_ms=0.7)
        s.record_pack_event("sess-A", prefix_hash="abcdef1234567890", prefix_stable=True, repacked=True, prefix_tokens=100, suffix_tokens=700,
                            budget_tokens=1000, selected_blocks=8, dropped_blocks=2, pack_ms=1.2)
        s.record_retrieval_event("sess-A", query_preview="knapsack  suffix\nbudget", hits_count=2, top_score=0.031, latency_ms=1.5,
                                 top_sources=[{"source": "turns", "score": 0.031}, {"source": "notes", "score": 0.02}])
        s.record_guardrail_intervention(row, kind="consecutive_run", detail="terminal x3", message="stop")
    return db


# -- Step 1: event tables ----------------------------------------------------------------------------

def test_event_persistence_and_shapes(tmp_path):
    db = _seed(tmp_path)
    with TelemetryStore(db) as s:
        packs = s.pack_event_rows("sess-A")  # newest first
        assert [p["repacked"] for p in packs] == [1, 0]
        assert packs[1]["prefix_hash"] == "abcdef123456" and packs[1]["prefix_stable"] == 1 and packs[1]["dead_ends_pruned"] == 1
        assert packs[1]["tokens_pruned"] == 50 and packs[1]["selected_blocks"] == 9 and packs[1]["pack_ms"] == 0.7
        assert all(p["fallback_passthrough"] == 0 and p["guardrail_triggered"] == 0 for p in packs)
        assert len(s.pack_event_rows()) == 2 and s.pack_event_rows("other") == []
        ev = s.retrieval_event_rows()[0]
        assert ev["query_preview"] == "knapsack suffix budget" and ev["mode"] == "hybrid" and ev["hits_count"] == 2 and ev["top_score"] == 0.031
        assert json.loads(ev["top_sources_json"]) == [{"source": "turns", "score": 0.031}, {"source": "notes", "score": 0.02}]
        assert s.retrieval_event_rows("other") == []


def test_migration_from_phase1_db(tmp_path):
    db = tmp_path / "old.db"
    with TelemetryStore(db) as s:
        row = s.upsert_session(hermes_home="h", session_id="old", model="m", now=1.0)
        s.record_api_call(row, usage=hermes_usage(prompt=500, cached=400), latency_ms=10.0, now=1.0)
    conn = sqlite3.connect(db)
    for table in ("pack_events", "retrieval_events", "guardrail_interventions", "context_packs"):
        conn.execute(f"DROP TABLE IF EXISTS {table}")
    conn.execute("UPDATE meta SET value = '1' WHERE key = 'schema_version'")
    conn.commit()
    conn.close()
    with TelemetryStore(db) as s:  # reopened: the additive IF NOT EXISTS DDL migrates it
        assert s.record_pack_event("old", fallback_passthrough=True) == 1
        assert s.record_retrieval_event("old", hits_count=0) == 1
        assert s.record_guardrail_intervention(1, kind="k") == 1
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0] == str(SCHEMA_VERSION)
    assert conn.execute("SELECT COUNT(*) FROM api_calls").fetchone()[0] == 1  # old rows intact
    assert conn.execute("SELECT COUNT(*) FROM pack_events").fetchone()[0] == 1 and conn.execute("SELECT fallback_passthrough FROM pack_events").fetchone()[0] == 1
    conn.close()


def test_engine_writes_a_pack_event_on_every_call(tmp_path):
    engine = CacheAwareContextEngine(tmp_path / "t.db", reserve_tokens=0)
    engine.context_length, engine.threshold_tokens = 100_000, 75_000
    engine.on_session_start("sess-P", hermes_home=str(tmp_path), platform="cli", model="m")
    assert engine.select_context([{"role": "system", "content": "SYS"}, {"role": "user", "content": "hi"}]) is None  # untouched
    assert engine.select_context(None) is None  # malformed -> fallback
    rows = engine.store.pack_event_rows("sess-P")
    assert len(rows) == 2 and rows[0]["fallback_passthrough"] == 1 and rows[1]["fallback_passthrough"] == 0
    assert rows[1]["prefix_stable"] == 1 and len(rows[1]["prefix_hash"]) == 12 and rows[1]["prefix_tokens"] == _message_cost({"content": "SYS"}) and rows[1]["pack_ms"] >= 0
    assert engine.select_context([{"role": "system", "content": "SYS2"}, {"role": "user", "content": "hi"}]) is None
    rows = engine.store.pack_event_rows("sess-P")
    assert rows[0]["prefix_stable"] == 0 and rows[0]["prefix_hash"] != rows[1]["prefix_hash"]  # host changed the system prompt
    snap = build_snapshot(tmp_path / "t.db", tmp_path / "nomem.db")
    assert snap["kpis"]["pack_events"] == 3 and snap["kpis"]["active"]["engine_status"] == "LOCKED PREFIX" and snap["kpis"]["prefix_stability_pct"] == pytest.approx(66.67, abs=0.01)
    assert engine.store.record_context_pack(  # sanity: the Phase 3 table still exists alongside
        engine._session_row, fingerprint="x", prefix_tokens=1, dynamic_tokens=2, budget_tokens=3, selected_count=1, dropped_count=0, method="none")
    engine.close()


def test_engine_pack_event_fields_on_dead_end_and_guardrail(tmp_path):
    engine = CacheAwareContextEngine(tmp_path / "t.db", reserve_tokens=0)
    engine.context_length, engine.threshold_tokens = 100_000, 75_000
    engine.on_session_start("sess-D", hermes_home=str(tmp_path), platform="cli", model="m")
    request = dead_end_request()
    loop = [{"role": "system", "content": "S"}, {"role": "user", "content": "run"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "terminal", "arguments": '{"command": "ls"}'}} for i in range(3)]}]
    loop += [{"role": "tool", "tool_call_id": f"c{i}", "content": '{"output": "fine"}'} for i in range(3)] + [{"role": "user", "content": "go on"}]
    out = engine.select_context(request + loop[1:])
    rows = engine.store.pack_event_rows("sess-D")
    assert len(rows) == 1 and rows[0]["dead_ends_pruned"] == 1 and rows[0]["tokens_pruned"] > 0 and rows[0]["guardrail_triggered"] == 1
    assert rows[0]["selected_blocks"] == len(out) - 1 and rows[0]["suffix_tokens"] == sum(_message_cost(m) for m in out[1:])
    assert rows[0]["repacked"] == 0 and rows[0]["dropped_blocks"] == 0
    engine.close()


def test_engine_pack_event_repack_fields(tmp_path):
    engine = CacheAwareContextEngine(tmp_path / "t.db", reserve_tokens=0)
    engine.context_length, engine.threshold_tokens = 4_000, 3_000
    engine.on_session_start("sess-R", hermes_home=str(tmp_path), platform="cli", model="m")
    history = [{"role": "system", "content": "S"}]
    for i in range(6):
        history += [{"role": "user", "content": f"q{i} " + "x" * 2000}, {"role": "assistant", "content": "a" * 2000}]
    history.append({"role": "user", "content": "newest"})
    assert isinstance(engine.select_context(history), list)
    rows = engine.store.pack_event_rows("sess-R")
    assert rows[0]["repacked"] == 1 and rows[0]["dropped_blocks"] > 0 and rows[0]["budget_tokens"] == 3_000
    assert rows[0]["prefix_tokens"] == _message_cost(history[0]) and rows[0]["suffix_tokens"] < sum(_message_cost(m) for m in history[1:])
    engine.close()


def test_provider_writes_retrieval_events(tmp_path):
    provider = CacheAwareMemoryProvider(db_path=tmp_path / "memory.db", embedder=HashedNgramEmbedder(32))
    provider.initialize("sess-M", hermes_home=str(tmp_path), platform="cli", agent_context="primary")
    provider.add_note("Prompt caching keeps the immutable prefix warm.", title="caching")
    block = provider.prefetch("immutable prefix warm")
    provider.handle_tool_call("cache_memory_search", {"query": "immutable prefix", "k": 2})
    with TelemetryStore() as s:  # the provider's default telemetry DB = CACHE_AWARE_CONTEXT_DB (temp, autouse fixture)
        rows = s.retrieval_event_rows("sess-M")
    assert len(rows) == 2 and rows[0]["hits_count"] == 1 and rows[1]["hits_count"] == 1 and rows[0]["mode"] == "bm25"   # embedder-aware default for the hashed-ngram embedder (BEIR audit: hybrid would score lower)
    assert json.loads(rows[0]["top_sources_json"])[0]["source"] == "notes" and rows[0]["latency_ms"] is not None and rows[0]["top_score"] > 0
    assert provider.counters["retrieval_events"] == 2 and block.startswith("<memory")
    provider.shutdown()
    assert provider._telemetry is None


def test_provider_telemetry_failure_is_fail_open(tmp_path, monkeypatch):
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    monkeypatch.setenv("CACHE_AWARE_CONTEXT_DB", str(blocker / "x.db"))  # parent is a file: the store cannot be created
    provider = CacheAwareMemoryProvider(db_path=tmp_path / "memory.db", embedder=HashedNgramEmbedder(32))
    provider.initialize("sess-F", hermes_home=str(tmp_path), platform="cli", agent_context="primary")
    provider.add_note("Prompt caching keeps the immutable prefix warm.", title="caching")
    assert provider.prefetch("immutable prefix warm").startswith("<memory") and provider.counters["retrieval_events"] == 0
    assert json.loads(provider.handle_tool_call("cache_memory_search", {"query": "immutable prefix"}))["count"] == 1
    provider.shutdown()


# -- Step 2: snapshot / server ------------------------------------------------------------------------

def test_snapshot_missing_and_empty(tmp_path):
    snap = build_snapshot(tmp_path / "none.db", tmp_path / "nomem.db")
    assert snap["telemetry"]["exists"] is False and snap["memory"]["exists"] is False and snap["telemetry"]["db"].endswith("none.db")
    assert snap["kpis"]["empty_state"] is True and snap["kpis"]["active"]["engine_status"] == "PASS-THROUGH"
    assert snap["telemetry"]["api_calls"] == [] and snap["telemetry"]["pack_events"] == [] and snap["summary"]["sessions"] == 0
    with TelemetryStore(tmp_path / "empty.db"):
        pass
    snap = build_snapshot(tmp_path / "empty.db", None)  # None memory -> default path (missing in tests)
    assert snap["telemetry"]["exists"] is True and snap["telemetry"]["counts"]["api_calls"] == 0 and snap["kpis"]["empty_state"] is True
    assert snap["telemetry"]["schema_version"] == str(SCHEMA_VERSION)


def test_snapshot_seeded_kpis(tmp_path):
    db = _seed(tmp_path)
    snap = build_snapshot(db, tmp_path / "nomem.db")
    k = snap["kpis"]
    assert k["api_calls"] == 3 and k["prompt_tokens"] == 3300 and k["cached_tokens"] == 2700 and k["uncached_tokens"] == 600
    assert k["cache_hit_pct"] == pytest.approx(81.82, abs=0.01) and k["tokens_saved"] == 2700
    assert k["cost_engine"] == pytest.approx(600 + 2700 / 5.4) and k["cost_saving_pct"] == pytest.approx(100 * (1 - k["usd_engine"] / k["usd_naive"]), abs=0.05)  # one USD model for % + $
    assert k["pack_events"] == 2 and k["pack_p50_ms"] == pytest.approx(0.95) and k["pack_p95_ms"] == pytest.approx(1.2, abs=0.03) and k["prefix_stability_pct"] == 100.0
    assert k["dead_ends_pruned"] == 1 and k["dead_ends_tokens_pruned"] == 50 and k["guardrail_alerts"] == 1 and k["loop_warnings"] == 1
    assert k["active"]["engine_status"] == "REPACKED" and k["active"]["prefix_hash"] == "abcdef123456" and k["active"]["repacked"] is True
    assert k["active"]["prefix_tokens"] == 100 and k["active"]["suffix_tokens"] == 700 and k["active"]["dropped_blocks"] == 2 and k["active"]["session_id"] == "sess-A"
    assert snap["summary"]["sessions"] == 1 and snap["summary"]["turns"] == 1 and snap["summary"]["p50_latency_ms"] == pytest.approx(121.0)
    assert snap["telemetry"]["sessions"][0]["cache_hit_ratio"] == pytest.approx(2700 / 3300) and snap["telemetry"]["sessions"][0]["session_id"] == "sess-A"
    assert snap["telemetry"]["api_calls"][0]["session_id"] == "sess-A" and snap["telemetry"]["api_calls"][0]["prompt_tokens"] == 1200
    assert snap["telemetry"]["retrieval_events"][0]["hits_count"] == 2 and snap["telemetry"]["loop_warnings"][0]["session_id"] == "sess-A"
    assert snap["telemetry"]["guardrail_interventions"][0]["kind"] == "consecutive_run" and snap["telemetry"]["counts"]["pack_events"] == 2


def test_memory_snapshot_int8_vs_float32(tmp_path):
    mem = tmp_path / "memory.db"
    with HybridEngine(mem, embedder=HashedNgramEmbedder(64)) as engine:
        engine.add_text("alpha beta gamma " * 10, path="notes/a.md", source="note")
        engine.add_text("delta epsilon " * 10, path="turns/t.md", source="turn")
    m = build_snapshot(tmp_path / "none.db", mem)["memory"]
    assert m["exists"] and m["chunks"] == 2 and m["vectors"] == 2 and m["dim"] == 64 and m["sources"] == {"note": 1, "turn": 1}
    assert m["embedder"] == "hashed-ngram" and m["bm25_docs"] == 2
    assert m["int8_mb"] == pytest.approx(2 * 72 / 1e6) and m["float32_mb"] == pytest.approx(2 * 256 / 1e6) and m["ratio"] == pytest.approx(256 / 72, abs=0.01)


def test_server_refuses_non_loopback_bind(tmp_path):
    with pytest.raises(ValueError, match="non-loopback"):
        DashboardServer("0.0.0.0", 0, telemetry_db=tmp_path / "t.db")
    with pytest.raises(ValueError):
        DashboardServer("192.168.1.5", 0)
    assert serve(0, telemetry_db=tmp_path / "t.db").server_address[0] == "127.0.0.1"  # default host is loopback
    from cache_aware_context.dashboard import server as server_module
    assert server_module.main(["--host", "0.0.0.0", "--port", "0", "--db", str(tmp_path / "t.db")]) == 1


def test_open_readonly_is_strictly_read_only(tmp_path):
    db = _seed(tmp_path)
    conn = open_readonly(db)
    assert conn is not None and conn.execute("SELECT COUNT(*) FROM api_calls").fetchone()[0] == 3
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute("INSERT INTO pack_events(session_id, ts) VALUES ('x', 1)")
    conn.close()
    assert open_readonly(tmp_path / "missing.db") is None and open_readonly(None) is None


@contextmanager
def _live(db, mem, *, runner=None, hermes=None, config_path=None):
    """Serve the HUD on an ephemeral loopback port. ``runner``/``hermes`` fake the Hermes CLI for control tests."""
    server = serve(0, telemetry_db=db, memory_db=mem, config_path=config_path)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    with pytest.MonkeyPatch.context() as mp:
        if hermes is not None:
            mp.setattr(srv, "resolve_hermes_cli", lambda: hermes)
        if runner is not None:
            mp.setattr(srv, "run_hermes", lambda args, *, timeout: runner(args, timeout=timeout))
        try:
            yield server
        finally:
            server.shutting_down = True
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


def _get(url, timeout=5.0):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.status, response.headers, response.read()


def _read_event(stream, timeout=5.0):
    """Read one SSE ``snapshot`` event from a raw HTTP stream (skipping heartbeats)."""
    while True:
        line = stream.readline()
        if not line:
            raise AssertionError("stream closed")
        if line.startswith(b"data: "):
            return json.loads(line[6:])
        if line.strip() in (b"", b": heartbeat", None) or line.startswith(b"event:") or line.startswith(b":"):
            continue


def test_http_index_snapshot_health_and_404(tmp_path):
    db = _seed(tmp_path)
    with _live(db, tmp_path / "nomem.db") as server:
        assert server.server_address[0] == "127.0.0.1" and server.url == f"http://127.0.0.1:{server.server_address[1]}/"
        status, headers, body = _get(server.url + "api/snapshot")
        assert status == 200 and headers["Content-Type"].startswith("application/json") and headers["Cache-Control"] == "no-cache"
        assert headers["ETag"].startswith('"') and json.loads(body)["kpis"]["api_calls"] == 3
        # versioned snapshot: an unchanged DB answers If-None-Match with a bodiless 304; a changed DB gets a new ETag
        import http.client, urllib.parse
        u = urllib.parse.urlsplit(server.url)
        conn = http.client.HTTPConnection(u.hostname, u.port, timeout=5)
        conn.request("GET", "/api/snapshot", headers={"If-None-Match": headers["ETag"]})
        cached = conn.getresponse(); assert cached.status == 304 and cached.read() == b"" and cached.headers["ETag"] == headers["ETag"]; conn.close()
        conn = http.client.HTTPConnection(u.hostname, u.port, timeout=5)
        conn.request("GET", "/api/snapshot", headers={"If-None-Match": '"stale"'})
        fresh = conn.getresponse(); assert fresh.status == 200 and fresh.headers["ETag"] == headers["ETag"]; fresh.read(); conn.close()
        with _live(db, tmp_path / "nomem.db") as again:   # same DBs, different process: the key still matches, the tag is content-derived
            assert again.snapshot_versioned()[0] == headers["ETag"]
        status, headers, body = _get(server.url)
        assert status == 200 and headers["Content-Type"].startswith("text/html") and headers["X-Content-Type-Options"] == "nosniff"
        assert b"Cache-Aware Context" in body and b"EventSource('/api/stream?interval=" in body and b"textContent" in body
        assert b"hermes config set context.engine cache-aware-context" in body and b"hermes gateway restart" in body
        assert b"innerHTML" not in body  # every dynamic string goes through textContent
        status, _, body = _get(server.url + "healthz")
        assert status == 200 and json.loads(body) == {"ok": True, "app": "cache-aware-context-hud"}
        with pytest.raises(urllib.error.HTTPError) as info:
            _get(server.url + "nope")
        assert info.value.code == 404


def test_sse_pushes_only_on_change_with_heartbeat(tmp_path):
    db = _seed(tmp_path)
    with _live(db, None) as server:
        server.interval_s, server.heartbeat_s = 0.05, 0.2
        before = change_key(db, None)
        response = urllib.request.urlopen(server.url + "api/stream", timeout=5.0)
        assert response.headers["Content-Type"].startswith("text/event-stream") and response.headers["Cache-Control"] == "no-cache"
        first = _read_event(response.fp)
        assert first["kpis"]["api_calls"] == 3 and first["kpis"]["active"]["engine_status"] == "REPACKED"
        with TelemetryStore(db) as s:  # a new API call row -> data_version / counts change
            s.record_api_call(1, usage=hermes_usage(prompt=10, cached=5), latency_ms=1.0)
        assert change_key(db, None) != before
        second = _read_event(response.fp)
        assert second["kpis"]["api_calls"] == 4
        response.close()


def test_change_key_is_stable_without_writes(tmp_path):
    db = _seed(tmp_path)
    assert change_key(db, tmp_path / "nomem.db") == change_key(db, tmp_path / "nomem.db")


# -- CLI ------------------------------------------------------------------------------------------------

def test_cli_watch_once(capsys, tmp_path, monkeypatch):
    _seed(tmp_path)
    monkeypatch.setenv("CACHE_AWARE_CONTEXT_DB", str(tmp_path / "telemetry.db"))
    monkeypatch.setenv("CACHE_AWARE_MEMORY_DB", str(tmp_path / "nomem.db"))
    assert cli_main(["watch", "--once"]) == 0
    out = capsys.readouterr().out
    assert "CACHE-AWARE CONTEXT" in out and "hit  81.8%" in out and "cached        2,700 tok" in out and "engine REPACKED  prefix abcdef123456" in out
    assert "last retrieval : 'knapsack suffix budget'" in out and "MISSING" not in out
    frame = render_watch_frame(build_snapshot(tmp_path / "none.db", tmp_path / "nomem.db"))
    assert "telemetry MISSING" in frame and "no live rows yet" in frame and "hermes config set context.engine cache-aware-context" in frame
