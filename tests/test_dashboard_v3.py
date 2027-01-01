"""HUD v3: import-hermes endpoint (auth + success), savings math, Mask IDs defaulting to OFF, 3D stack / chart payload fields."""

from __future__ import annotations

import json
import urllib.request

import pytest

from cache_aware_context.dashboard import build_snapshot
from cache_aware_context.telemetry.hermes_importer import HermesHistoryImporter
from cache_aware_context.telemetry.store import TelemetryStore
from test_dashboard import _get, _live, _seed
from test_dashboard_control import _post
from test_hermes_importer import _state_db


def test_savings_math_is_unambiguous_and_kpi_payload_has_chart_and_stack_fields(tmp_path):
    # 3 calls: 1000 prompt (900 cached) each + 100 completion; 2 pack events (one with dead-ends / guardrail / dropped blocks)
    db = tmp_path / "t.db"
    with TelemetryStore(db) as s:
        row = s.upsert_session(hermes_home="h", session_id="s1", model="glm-5.4")
        for i in range(3):
            s.record_api_call(row, usage={"prompt_tokens": 1000, "cached_tokens": 900, "input_tokens": 100, "completion_tokens": 100, "total_tokens": 1100, "cache_read_tokens": 900, "cache_write_tokens": 0, "reasoning_tokens": 0}, latency_ms=10000.0 + i * 1000, now=100 + i)
        s.record_pack_event("s1", ts=101, prefix_hash="3f9c2a7b1e4d", prefix_stable=1, repacked=0, prefix_tokens=2000, suffix_tokens=4000, budget_tokens=10000, selected_blocks=10, dropped_blocks=0, dead_ends_pruned=0, tokens_pruned=0, guardrail_triggered=0, pack_ms=5.0)
        s.record_pack_event("s1", ts=102, prefix_hash="3f9c2a7b1e4d", prefix_stable=1, repacked=1, prefix_tokens=2000, suffix_tokens=5000, budget_tokens=10000, selected_blocks=8, dropped_blocks=2, dead_ends_pruned=3, tokens_pruned=9100, guardrail_triggered=1, pack_ms=15.0)
    k = build_snapshot(db, None)["kpis"]
    rates = k["usd_rates"]
    uncached, cached, completion = 300, 2700, 300
    assert k["usd_engine"] == pytest.approx((uncached * rates["uncached_input"] + cached * rates["cached_input"] + completion * rates["output"]) / 1e6, abs=1e-6)
    assert k["usd_naive"] == pytest.approx((3000 * rates["uncached_input"] + completion * rates["output"]) / 1e6, abs=1e-6)
    assert k["usd_saved"] == pytest.approx(k["usd_naive"] - k["usd_engine"], abs=1e-6)
    assert k["cost_saving_pct"] == pytest.approx(100 * k["usd_saved"] / k["usd_naive"], abs=0.01)   # "X% saved", never labelled as cost
    assert k["cache_hit_pct"] == pytest.approx(90.0) and k["cache_misses"] == 0
    assert k["api_p50_ms"] == 11000.0 and k["pack_p50_ms"] == 10.0 and k["overhead_pct"] == pytest.approx(100 * 10.0 / 11000.0, abs=1e-3)
    assert k["active_blocks"] == 2 and k["dead_ends_pruned"] == 3 and k["dead_ends_tokens_pruned"] == 9100 and k["guardrail_alerts"] == 0
    assert k["active"]["repacked"] is True and k["prefix_stability_pct"] == 100.0
    assert k["sessions_live"] == 1 and k["sessions_history"] == 0 and k["sessions_live"] + k["sessions_history"] == 1


def test_hud_html_has_3d_stage_honest_cards_and_mask_default_off(tmp_path):
    with _live(_seed(tmp_path), tmp_path / "m.db") as server:
        status, _, body = _get(server.url)
    html = body.decode("utf-8")
    # HUD v4.1: dedicated 3D stage (Timeline | Context Flow) with demand-driven rendering, bug-free bento cards, deep dive
    for needle in ('<script src="/vendor/three.min.js"></script>', 'id="stage"', 'id="gl"', 'id="callout"', 'id="viewMode"', 'data-v="timeline"', 'data-v="flow"',
                   'id="themeSeg"', 'data-t="light"', 'data-t="dark"', 'id="legend"', 'id="hint"', 'id="lblOldest"', 'id="lblLatest"', 'id="tick250"',
                   'id="zoneA"', 'id="zoneB"', 'id="zoneC"', 'id="caps"', 'id="chart"', 'id="ringLock"', 'id="ringLockT"', 'id="ringHit"', 'id="ringInt8"',
                   'id="saveBar"', 'id="saveMark"', 'id="budgetBar"', 'id="budgetA"', 'id="budgetB"', 'id="tilePruned"', 'id="tileMem"', 'id="spectrum"' if False else 'id="deep"',
                   'data-tab="audit"', 'id="drawerBtn"', 'Engine &amp; Controls', '/api/control/import-hermes', '/api/audit/summary', 'id="maskBtn"', 'Misses <50%',
                   'prefers-reduced-motion', 'font-variant-numeric:tabular-nums', 'new THREE.WebGLRenderer', 'EdgesGeometry', 'requestFrame', 'cancelAnimationFrame(frameHandle)', 'visibilitychange'):
        assert needle in html, needle
    # demand-driven loop: no unconditional self-scheduling rAF at the end of the frame function
    assert "if (moving) requestFrame(); else lastTime = 0;" in html   # the frame loop only re-arms itself while something moves
    # ring labels are HTML spans centred over the SVG (never <text> inside the rotated ring)
    assert '<span class="val" id="ringLockT">' in html and '<text' not in html
    assert "localStorage.getItem('cac-hud-mask')" not in html and "cac-hud-mask" not in html   # Mask IDs always starts OFF
    assert "innerHTML" not in html and "cdn.jsdelivr" not in html and "unpkg.com" not in html   # offline: nothing loaded from a CDN
    assert html.index('class="stage"') < html.index('class="bento"') and "margin:-" not in html   # stage strictly above the cards, no overlap trick


def test_vendored_three_js_and_audit_summary_are_served(tmp_path):
    from cache_aware_context.dashboard import audit_summary, resolve_asset

    assert resolve_asset("three.min.js") is not None and resolve_asset("three.min.js").name == "three.min.js"
    with _live(_seed(tmp_path), tmp_path / "m.db") as server:
        status, headers, body = _get(server.url + "vendor/three.min.js")
        assert status == 200 and headers["Content-Type"].startswith("text/javascript") and b"THREE" in body and b"WebGLRenderer" in body
        assert b"console.warn(" not in body[:400]   # the UMD deprecation notice was stripped
        assert len(body) < 800_000
        import http.client, urllib.parse
        u = urllib.parse.urlsplit(server.url)
        conn = http.client.HTTPConnection(u.hostname, u.port, timeout=5); conn.request("GET", "/vendor/../../AGENTS.md")   # raw path: no client-side normalisation
        assert conn.getresponse().status == 404; conn.close()
        conn = http.client.HTTPConnection(u.hostname, u.port, timeout=5); conn.request("GET", "/vendor/LICENSE.three.txt")
        assert conn.getresponse().status == 404; conn.close()   # only the allowlisted file is reachable
        status, _, body = _get(server.url + "api/audit/summary")
        data = json.loads(body)
        assert data["ok"] is True and "available" in data
        if data["available"]:   # the committed metrics-only audit files
            assert set(data) >= {"external_ir", "replay"} and "metrics" in data["external_ir"] and "scifact" == data["external_ir"]["dataset"]
    summary = audit_summary()
    if summary["available"]:
        assert summary["external_ir"]["metrics"]["rank_bm25"]["nDCG@10"] == summary["external_ir"]["metrics"]["bm25_okapi"]["nDCG@10"]  # external parity, in the HUD too


def test_api_call_window_is_ordered_by_time_so_live_rows_survive_a_history_import(tmp_path):
    import time as _time

    state = _state_db(tmp_path)
    tel = tmp_path / "tel.db"
    with TelemetryStore(tel) as s:
        row = s.upsert_session(hermes_home="live-home", session_id="live-now", model="glm-5.4")
        s.record_api_call(row, usage={"prompt_tokens": 1000, "cached_tokens": 900, "input_tokens": 100, "completion_tokens": 5, "total_tokens": 1005, "cache_read_tokens": 900, "cache_write_tokens": 0, "reasoning_tokens": 0}, latency_ms=1234.0, now=_time.time())
    HermesHistoryImporter(state, tel).run()  # 4 older history rows get the HIGHER ids
    snap = build_snapshot(tel, None, limit=1)
    assert [c["session_id"] for c in snap["telemetry"]["api_calls"]] == ["live-now"] and snap["telemetry"]["api_calls"][0]["latency_ms"] == 1234.0
    assert snap["kpis"]["api_p50_ms"] == 1234.0 and snap["kpis"]["sessions_live"] == 1 and snap["kpis"]["sessions_history"] == 4


def test_import_hermes_endpoint_requires_token_and_loopback_then_imports(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    state = _state_db(tmp_path)
    (home / "state.db").write_bytes(state.read_bytes())
    monkeypatch.setenv("HERMES_HOME", str(home))
    tel = tmp_path / "tel.db"
    with _live(tel, tmp_path / "m.db", config_path=home / "config.yaml") as server:
        status, data = _post(server.url + "api/control/import-hermes", {"include_memory": False}, token=None)
        assert status == 403 and data["ok"] is False
        status, data = _post(server.url + "api/control/import-hermes", {"include_memory": False}, token="wrong")
        assert status == 403
        status, data = _post(server.url + "api/control/import-hermes", {"include_memory": False}, token=server.token, origin="https://evil.example")
        assert status == 403 and "loopback" in data["error"].lower()
        status, data = _post(server.url + "api/control/import-hermes", {"include_memory": True}, token=server.token)
        assert status == 200, data
        assert data["ok"] is True and data["report"]["sessions_imported"] == 4 and data["report"]["sessions_found"] == 4
        assert data["report"]["memory_chunks_added"] >= 3 and data["report"]["hermes_db"].endswith("state.db")
        assert "m1" not in json.dumps(data) and "Please explain" not in json.dumps(data)   # counts only, never content
        with TelemetryStore(tel, read_only=True) as s:
            assert s.counts()["sessions"] == 4 and set(s.session_sources(str(home.resolve())).values()) == {"hermes_history"}
        # the stream now reports the imported sessions with their source tag
        snap = json.loads(_get(server.url + "api/snapshot")[2])
        assert snap["kpis"]["sessions_history"] == 4 and {s["source"] for s in snap["telemetry"]["sessions"]} == {"hermes_history"}
        assert {c["source"] for c in snap["telemetry"]["api_calls"]} == {"hermes_history"}   # rows carry the tag for the HISTORY badge
        assert all(c["uncached_tokens"] == c["input_tokens"] for c in snap["telemetry"]["api_calls"])
        assert snap["telemetry"]["sessions"][0]["started_at"] and snap["control"]["sources"]["history_exists"] is True
        status, data = _post(server.url + "api/control/import-hermes", {"include_memory": False}, token=server.token)   # idempotent
        assert status == 200 and data["report"]["sessions_imported"] == 0


def test_import_hermes_endpoint_reports_missing_history_cleanly(tmp_path, monkeypatch):
    home = tmp_path / "empty-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    with _live(tmp_path / "tel.db", tmp_path / "m.db", config_path=home / "config.yaml") as server:
        status, data = _post(server.url + "api/control/import-hermes", {}, token=server.token)
        assert status == 409 and data["ok"] is False and "not found" in data["error"]
        assert not (tmp_path / "tel.db").exists()
