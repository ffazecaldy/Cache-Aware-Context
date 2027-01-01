"""HUD v2.5: static assets (icon allowlist, traversal), SSE ``?interval`` clamping, dual-DB reactive stream,
``control`` in the snapshot, read-only hybrid memory search, multi-size ICO packing, shortcut icon."""

from __future__ import annotations

import json
import sys
import struct
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

import pytest

from cache_aware_context import launcher
from cache_aware_context.dashboard import build_snapshot, parse_interval, resolve_asset, serve
from cache_aware_context.dashboard.server import ASSET_ALLOWLIST, MemorySearcher, parse_interval as parse_interval_fn
from cache_aware_context.icons import ICO_SIZES, IconBuildError, pack_ico, parse_ico, png_size
from cache_aware_context.retrieval.embedder import HashedNgramEmbedder
from cache_aware_context.retrieval.hybrid import HybridEngine
from test_dashboard import _get, _live, _read_event, _seed


def _get_any(url, timeout=5.0):
    """GET returning (status, body) even for 4xx responses."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _memory_db(tmp_path):
    """A small read-only-searchable index: 3 distinct notes + one unrelated."""
    mem = tmp_path / "memory.db"
    with HybridEngine(mem, embedder=HashedNgramEmbedder(64)) as engine:
        engine.add_text("The knapsack packer chooses context blocks under the token budget of the dynamic suffix.", path="notes/packer.md", source="note")
        engine.add_text("Reciprocal rank fusion combines BM25 lexical rankings with int8 vector rankings.", path="notes/fusion.md", source="note")
        engine.add_text("SQLite WAL mode keeps concurrent readers fast while the writer commits chunks.", path="turns/t.md", source="turn")
        engine.add_text("Completely unrelated text about gardening and tomatoes.", path="notes/garden.md", source="note")
    return mem


# -- Step 1: static assets + icon ----------------------------------------------------------------------

def test_favicon_and_assets_are_served_from_the_allowlist(tmp_path):
    with _live(_seed(tmp_path), tmp_path / "nomem.db") as server:
        status, headers, body = _get(server.url + "favicon.ico")
        assert status == 200 and headers["Content-Type"] == "image/x-icon" and headers["Cache-Control"].startswith("public, max-age=86400")
        frames = parse_ico(body)
        assert [f["size"] for f in frames] == sorted(ICO_SIZES, reverse=True) and all(f["format"] == "png" and f["bpp"] == 32 for f in frames)
        assert len(body) < 150 * 1024  # compact
        status, headers, body = _get(server.url + "assets/app-icon.png")
        assert status == 200 and headers["Content-Type"] == "image/png" and png_size(body) == (512, 512) and len(body) < 300 * 1024
        assert resolve_asset("app-icon.ico").name == "app-icon.ico" and resolve_asset("index.html") is None
        assert set(ASSET_ALLOWLIST) == {"app-icon.ico", "app-icon.png", "three.min.js"}
        # the HUD page references both
        _, _, html = _get(server.url)
        assert b'<link rel="icon" href="/favicon.ico">' in html and b'src="/assets/app-icon.png"' in html


@pytest.mark.parametrize("bad", ["../AGENTS.md", "..%2FAGENTS.md", "index.html", "app-icon.ico%00.txt", "sub/app-icon.png", ""])
def test_asset_traversal_and_unknown_names_are_404(tmp_path, bad):
    with _live(_seed(tmp_path), tmp_path / "nomem.db") as server:
        try:
            status, _, body = _get(server.url + "assets/" + bad)
        except urllib.error.HTTPError as exc:
            status, body = exc.code, exc.read()
        assert status == 404 and b"not found" in body and b"AGENTS" not in body


def test_pack_ico_round_trip_with_generated_png_frames():
    def tiny_png(size):
        raw = b"".join(b"\x00" + b"\x01\x02\x03\x04" * size for _ in range(size))  # one filter byte + RGBA rows
        chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
        return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")

    frames = {size: tiny_png(size) for size in ICO_SIZES}
    data = pack_ico(frames)
    reserved, kind, count = struct.unpack("<HHH", data[:6])
    assert (reserved, kind, count) == (0, 1, 5)
    parsed = parse_ico(data)
    assert [p["size"] for p in parsed] == [256, 64, 48, 32, 16] and parsed[0]["offset"] == 6 + 16 * 5
    assert all(data[p["offset"]:p["offset"] + 8] == b"\x89PNG\r\n\x1a\n" for p in parsed)  # untouched PNG frames
    assert sum(p["bytes"] for p in parsed) + 86 == len(data)
    with pytest.raises(IconBuildError):
        pack_ico({16: tiny_png(32)})  # frame size mismatch
    with pytest.raises(IconBuildError):
        pack_ico({})
    with pytest.raises(IconBuildError):
        png_size(b"not a png")
    assert png_size(frames[16]) == (16, 16)


def test_committed_icon_frames_are_png_and_compact():
    from pathlib import Path

    icon = Path(__file__).resolve().parents[1] / "docs" / "assets" / "app-icon.ico"
    if not icon.exists():
        pytest.skip("app-icon.ico not built on this checkout")
    data = icon.read_bytes()
    assert len(data) < 150 * 1024 and [p["size"] for p in parse_ico(data)] == [256, 64, 48, 32, 16]


# -- Step 2: dual-DB stream + interval + control ------------------------------------------------------------

@pytest.mark.parametrize("query, expected", [("interval=1", 1.0), ("interval=0.05", 0.5), ("interval=20", 10.0), ("interval=abc", 1.0), ("", 1.0), (None, 1.0), ("interval=2.5", 2.5)])
def test_parse_interval_clamps_server_side(query, expected):
    assert parse_interval(query) == expected and parse_interval_fn(query) == expected


def test_stream_honours_interval_and_follows_both_dbs(tmp_path):
    db = _seed(tmp_path)
    mem = tmp_path / "memory.db"
    assert not mem.exists()
    with _live(db, mem) as server:
        response = urllib.request.urlopen(server.url + "api/stream?interval=0.5", timeout=5.0)
        first = _read_event(response.fp)
        assert first["memory"]["exists"] is False and first["control"]["context_engine"] is not None and "restart" in first["control"]["restart_hint"]
        # memory.db is CREATED while the HUD runs -> the next snapshot shows it without any restart
        _memory_db(tmp_path)
        second = _read_event(response.fp)
        assert second["memory"]["exists"] is True and second["memory"]["chunks"] == 4 and second["memory"]["sources"] == {"note": 3, "turn": 1}
        # a telemetry write in another connection -> next snapshot
        from cache_aware_context.telemetry.store import TelemetryStore
        with TelemetryStore(db) as s:
            s.record_api_call(1, usage={"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11, "input_tokens": 10, "output_tokens": 1, "cache_read_tokens": 0, "cache_write_tokens": 0, "reasoning_tokens": 0}, latency_ms=1.0)
        third = _read_event(response.fp)
        assert third["kpis"]["api_calls"] == 4 and third["kpis"]["active"]["engine_status"] == "REPACKED"
        response.close()


def test_snapshot_contains_control_status(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("context:\n  engine: cache-aware-context\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    snap = build_snapshot(_seed(tmp_path), tmp_path / "nomem.db", include_control=True)
    assert snap["control"]["context_engine"] == "cache-aware-context" and snap["control"]["memory_provider"] is None
    assert build_snapshot(tmp_path / "none.db", None)["control"] is None  # plain snapshots stay cheap


# -- Step 3: read-only hybrid memory search -------------------------------------------------------------

def test_memory_search_endpoint_on_missing_empty_and_seeded_index(tmp_path):
    mem = _memory_db(tmp_path)
    before = mem.stat().st_size
    with _live(_seed(tmp_path), mem) as server:
        status, _, body = _get(server.url + "api/memory/search?q=knapsack%20budget&mode=hybrid&k=3")
        assert status == 200
        res = json.loads(body)
        assert res["ok"] and res["exists"] and res["chunks"] == 4 and res["mode"] == "hybrid" and res["k"] == 3 and res["latency_ms"] >= 0
        assert res["results"][0]["path"] == "notes/packer.md" and res["results"][0]["start_line"] == 1 and res["results"][0]["end_line"] == 1
        assert set(res["results"][0]["breakdown"]) == {"bm25", "vector"} and res["results"][0]["breakdown"]["bm25"] + res["results"][0]["breakdown"]["vector"] == pytest.approx(1.0)
        assert "knapsack" in res["results"][0]["text"] and res["results"][0]["ranks"]["bm25"] == 1
        for mode in ("bm25", "vector"):
            status, _, body = _get(server.url + f"api/memory/search?q=reciprocal+rank+fusion&mode={mode}")
            res = json.loads(body)
            assert status == 200 and res["results"] and res["results"][0]["path"] == "notes/fusion.md" and set(res["results"][0]["breakdown"]) == {mode}
        status, body = _get_any(server.url + "api/memory/search?q=x&mode=cosine")
        assert status == 400 and "mode must be one of" in json.loads(body)["error"]
        status, _, body = _get(server.url + "api/memory/search?q=x&k=999&mode=bm25")
        assert json.loads(body)["k"] == 25
        status, _, body = _get(server.url + "api/memory/search?q=" + "a" * 600)
        assert len(json.loads(body)["query"]) == 500
        status, _, body = _get(server.url + "api/memory/search?mode=hybrid")  # empty query -> no results, no error
        assert status == 200 and json.loads(body)["results"] == []
    assert mem.stat().st_size == before  # strictly read-only: the index was never written


def test_memory_search_missing_db_is_not_created_and_empty_db_gives_note(tmp_path):
    missing = tmp_path / "missing" / "memory.db"
    searcher = MemorySearcher(missing)
    assert searcher.search("anything")["exists"] is False and "cache-aware-context index" in searcher.search("anything")["note"]
    assert not missing.exists()
    empty = tmp_path / "empty.db"
    with HybridEngine(empty, embedder=HashedNgramEmbedder(32)):
        pass
    res = MemorySearcher(empty).search("anything")
    assert res["exists"] is True and res["chunks"] == 0 and res["results"] == [] and "index" in res["note"]


def test_memory_searcher_reloads_when_the_index_changes(tmp_path):
    mem = tmp_path / "memory.db"
    searcher = MemorySearcher(mem)
    assert searcher.search("gardening")["exists"] is False
    with HybridEngine(mem, embedder=HashedNgramEmbedder(64)) as engine:
        engine.add_text("gardening tomatoes", path="notes/g.md", source="note")
        assert searcher.search("gardening tomatoes")["results"][0]["path"] == "notes/g.md"
        engine.add_text("knapsack suffix budget packer", path="notes/k.md", source="note")  # committed in another process/connection
    assert searcher.search("knapsack suffix")["results"][0]["path"] == "notes/k.md" and searcher.search("gardening tomatoes")["chunks"] == 2


# -- shortcut icon -------------------------------------------------------------------------------------------

def test_shortcut_icon_prefers_the_app_icon_when_built(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    pythonw = tmp_path / "venv" / "pythonw.exe"
    pythonw.parent.mkdir(parents=True)
    pythonw.write_bytes(b"MZ")
    recorded = {}

    def fake_run(cmd, **kwargs):
        recorded["env"] = kwargs["env"]
        Path(kwargs["env"]["CAC_HUD_LNK"]).write_bytes(b"lnk")
        return type("Proc", (), {"returncode": 0, "stdout": "", "stderr": ""})()
    repo = tmp_path / "repo"
    (repo / "docs" / "assets").mkdir(parents=True)
    lnk = launcher.install_shortcut(port=8765, desktop=tmp_path / "Desktop", repo_root=repo, pythonw=pythonw, runner=fake_run)
    assert lnk.exists() and recorded["env"]["CAC_HUD_ICON"] == str(pythonw) + ",0"  # no icon yet -> interpreter icon
    (repo / "docs" / "assets" / "app-icon.ico").write_bytes(b"\x00\x00\x01\x00")
    launcher.install_shortcut(port=8765, desktop=tmp_path / "Desktop", repo_root=repo, pythonw=pythonw, runner=fake_run)
    assert recorded["env"]["CAC_HUD_ICON"] == str(repo / "docs" / "assets" / "app-icon.ico") + ",0"
    assert launcher.shortcut_icon(repo, pythonw).endswith("app-icon.ico,0")




