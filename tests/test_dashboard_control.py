"""HUD v2 control center: health / single-instance probe, CSRF + loopback authorization, allowlisted mode switch,
gateway restart (never the real ``hermes`` in tests), graceful shutdown, silent-start log, Desktop shortcut."""

from __future__ import annotations

import http.server
import importlib
import json
import socket
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from cache_aware_context import launcher
from cache_aware_context.dashboard import server as srv
from cache_aware_context.dashboard import (
    APP_ID, CONTROL_TARGETS, DashboardServer, HermesCliUnavailable, control_status, hud_log_path, probe_health, read_config_modes,
    restart_gateway, run, serve, switch_mode, write_startup_error,
)
from cache_aware_context.launcher import SHORTCUT_NAME, SHORTCUT_SCRIPT, ShortcutError, shortcut_arguments, shortcut_environment
from test_dashboard import _get, _live, _read_event, _seed


@pytest.fixture(autouse=True)
def _never_call_the_real_hermes(monkeypatch):
    """Control-plane tests must never touch the user's real ``hermes`` CLI / config: no resolver unless a test fakes it."""
    monkeypatch.setattr(srv, "resolve_hermes_cli", lambda: None)


def _post(url, body=None, *, token=None, origin="http://127.0.0.1", host=None, timeout=5.0):
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["X-HUD-Token"] = token
    if origin is not None:
        headers["Origin"] = origin
    if host is not None:
        headers["Host"] = host
    request = urllib.request.Request(url, data=json.dumps(body or {}).encode("utf-8"), method="POST", headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8") or "{}")


# -- health + single instance ---------------------------------------------------------------------------

def test_health_payload_and_endpoint(tmp_path):
    with _live(_seed(tmp_path), tmp_path / "nomem.db") as server:
        status, headers, body = _get(server.url + "api/health")
        assert status == 200 and json.loads(body) == {"ok": True, "app": APP_ID} and headers["Cache-Control"] == "no-store"
        assert probe_health(server.server_address[1]) == "running"
        assert probe_health(server.server_address[1], "127.0.0.1") == "running"


def test_probe_distinguishes_our_hud_foreign_and_free(tmp_path):
    class Foreign(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok": true}')  # answers /api/health but is not our app
        def log_message(self, *a):
            return
    foreign = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Foreign)
    threading.Thread(target=foreign.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    try:
        assert probe_health(foreign.server_address[1]) == "foreign"
    finally:
        foreign.shutdown()
        foreign.server_close()
    with socket.socket() as probe:  # a port nothing listens on
        probe.bind(("127.0.0.1", 0))
        free_port = probe.getsockname()[1]
    assert probe_health(free_port, timeout=0.3) == "free"


def test_run_reuses_running_instance_and_refuses_foreign_port(tmp_path, monkeypatch):
    opened = []
    assert run(8765, probe=lambda port, host: "running", opener=opened.append, stream=sys.stderr) == 0
    assert opened == ["http://127.0.0.1:8765/"]  # second launch just opens the browser, nothing bound
    assert run(8765, probe=lambda port, host: "foreign", opener=opened.append, stream=sys.stderr) == 1 and len(opened) == 1
    # bind failure (port taken by a foreign server but probe lied) -> 1, nothing opened
    class Foreign(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            return
    foreign = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Foreign)
    threading.Thread(target=foreign.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    try:
        port = foreign.server_address[1]
        assert run(port, telemetry_db=tmp_path / "t.db", probe=lambda p, h: "free", opener=opened.append, stream=sys.stderr) == 1
    finally:
        foreign.shutdown()
        foreign.server_close()


# -- CSRF + loopback authorization ----------------------------------------------------------------------

def test_post_without_token_or_with_bad_origin_or_host_is_403(tmp_path):
    with _live(_seed(tmp_path), tmp_path / "nomem.db") as server:
        url = server.url
        assert _post(url + "api/shutdown", token=None)[0] == 403                # missing token
        assert _post(url + "api/shutdown", token="wrong")[0] == 403             # wrong token
        assert _post(url + "api/shutdown", token=server.token, origin="http://evil.example")[0] == 403  # non-loopback Origin
        assert _post(url + "api/shutdown", token=server.token, origin="null")[0] == 403
        assert _post(url + "api/shutdown", token=server.token, host="evil.example")[0] == 403         # non-loopback Host
        assert _post(url + "api/control/mode", {"target": "context.engine", "value": "compressor"}, token=None)[0] == 403
        assert _post(url + "api/control/restart-gateway", token=None)[0] == 403
        status, _, _ = _get(url + "api/snapshot")  # still alive: nothing was shut down or switched
        assert status == 200
        assert server.shutting_down is False


def test_mode_rejects_non_allowlisted_values_without_running_anything(tmp_path):
    calls = []
    with _live(_seed(tmp_path), tmp_path / "nomem.db", runner=lambda args, timeout: calls.append(args), hermes="C:/fake/hermes.cmd") as server:
        for target, value in (("context.engine", "rm -rf /"), ("context.engine", "cache-aware-evil"), ("memory.provider", "chroma"),
                              ("plugins.enabled", "x"), ("", "")):
            status, payload = _post(server.url + "api/control/mode", {"target": target, "value": value}, token=server.token)
            assert status == 400, (target, value, payload)
            assert "must be one of" in payload["error"] or "unknown control target" in payload["error"]
        assert calls == []  # nothing executed
        assert CONTROL_TARGETS == {"context.engine": ("cache-aware-context", "cache-aware-telemetry", "compressor"),
                                   "memory.provider": ("cache-aware-memory", "none")}


def test_mode_runs_hermes_config_set_without_shell_and_reports_restart(tmp_path):
    calls = []

    def fake_runner(args, *, timeout):
        calls.append((args, timeout))
        return subprocess.CompletedProcess(args, 0, "set context.engine = cache-aware-telemetry\n", "")
    with _live(_seed(tmp_path), tmp_path / "nomem.db", runner=fake_runner, hermes="C:/fake/hermes.cmd") as server:
        status, payload = _post(server.url + "api/control/mode", {"target": "context.engine", "value": "cache-aware-telemetry"}, token=server.token)
        assert status == 200 and payload["ok"] and payload["restart_required"] is True and "set context.engine" in payload["stdout"]
        status, payload = _post(server.url + "api/control/mode", {"target": "memory.provider", "value": "none"}, token=server.token)
        assert status == 200 and payload["ok"] and payload["value"] == "none"
    assert [c[0] for c in calls] == [["config", "set", "context.engine", "cache-aware-telemetry"], ["config", "set", "memory.provider", "none"]]
    assert all(c[1] == srv.HERMES_TIMEOUT_S for c in calls)


def test_mode_without_hermes_on_path_is_503_and_runs_nothing(tmp_path):
    with _live(_seed(tmp_path), tmp_path / "nomem.db") as server:  # autouse fixture: hermes not on PATH, no runner
        status, payload = _post(server.url + "api/control/mode", {"target": "context.engine", "value": "compressor"}, token=server.token)
        assert status == 503 and "not found on PATH" in payload["error"]


def test_restart_gateway_reports_output_or_timeout(tmp_path):
    def ok_runner(args, *, timeout):
        return subprocess.CompletedProcess(args, 0, "gateway restarted\n", "")
    with _live(_seed(tmp_path), tmp_path / "nomem.db", runner=ok_runner, hermes="hermes.exe") as server:
        status, payload = _post(server.url + "api/control/restart-gateway", token=server.token)
        assert status == 200 and payload["ok"] and payload["stdout"] == "gateway restarted"

    def slow_runner(args, *, timeout):
        raise subprocess.TimeoutExpired(args, timeout)
    with _live(_seed(tmp_path), tmp_path / "nomem.db", runner=slow_runner, hermes="hermes.exe") as server:
        status, payload = _post(server.url + "api/control/restart-gateway", token=server.token)
        assert status == 504 and "timed out" in payload["error"]
    with _live(_seed(tmp_path), tmp_path / "nomem.db") as server:  # autouse fixture: no hermes on PATH
        status, payload = _post(server.url + "api/control/restart-gateway", token=server.token)
        assert status == 503 and "not found on PATH" in payload["error"]


def test_run_hermes_uses_shell_false_and_the_resolved_executable(monkeypatch):
    recorded = {}
    monkeypatch.setattr(srv, "resolve_hermes_cli", lambda: "C:/tools/hermes.cmd")

    def fake_run(cmd, **kwargs):
        recorded["cmd"], recorded["kwargs"] = cmd, kwargs
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(srv.subprocess, "run", fake_run)
    srv.run_hermes(["config", "set", "context.engine", "compressor"], timeout=15)
    assert recorded["cmd"] == ["C:/tools/hermes.cmd", "config", "set", "context.engine", "compressor"]
    assert recorded["kwargs"]["shell"] is False and recorded["kwargs"]["timeout"] == 15
    monkeypatch.setattr(srv, "resolve_hermes_cli", lambda: None)
    with pytest.raises(HermesCliUnavailable):
        srv.run_hermes(["gateway", "restart"], timeout=20)


# -- control status ----------------------------------------------------------------------------------------

def test_control_status_reads_config_read_only_and_memory_stats(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    home.mkdir()
    (home / "config.yaml").write_text("model:\n  default: glm-5.4\ncontext:\n  engine: cache-aware-telemetry  # active\nmemory:\n  memory_enabled: true\n  provider: \"cache-aware-memory\"\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    assert read_config_modes() == {"config_path": str(home / "config.yaml"), "exists": True, "context_engine": "cache-aware-telemetry", "memory_provider": "cache-aware-memory"}
    status = control_status(tmp_path / "nomem.db")
    assert status["context_engine"] == "cache-aware-telemetry" and status["memory_provider"] == "cache-aware-memory"
    assert status["hermes_cli"] is None and status["allowed"]["context.engine"] == list(CONTROL_TARGETS["context.engine"]) and "restart" in status["restart_hint"]
    assert status["memory"]["exists"] is False
    monkeypatch.delenv("HERMES_HOME")
    deploy_module = importlib.import_module("cache_aware_context.plugin.deploy")  # the module (``plugin.deploy`` is shadowed by the function)
    monkeypatch.setattr(deploy_module, "resolve_hermes_home", lambda *a, **k: tmp_path / "elsewhere")
    assert read_config_modes()["exists"] is False and read_config_modes()["context_engine"] is None
    with _live(_seed(tmp_path), tmp_path / "nomem.db", config_path=home / "config.yaml") as server:
        status_, _, body = _get(server.url + "api/control/status")
        assert status_ == 200 and json.loads(body)["context_engine"] == "cache-aware-telemetry"


# -- graceful shutdown -------------------------------------------------------------------------------------

def test_authenticated_shutdown_stops_the_server_and_closes_sse(tmp_path):
    with _live(_seed(tmp_path), tmp_path / "nomem.db") as server:
        server.interval_s = 0.05
        stream = urllib.request.urlopen(server.url + "api/stream", timeout=5.0)
        assert _read_event(stream.fp)["kpis"]["api_calls"] == 3
        status, payload = _post(server.url + "api/shutdown", token=server.token, origin=f"http://127.0.0.1:{server.server_address[1]}")
        assert status == 200 and payload == {"ok": True, "status": "shutting_down"}
        # the SSE loop ends with a shutdown event (instead of hanging) …
        lines = b""
        while b"event: shutdown" not in lines:
            chunk = stream.fp.readline()
            assert chunk, "stream closed without a shutdown event"
            lines += chunk
        stream.close()
    # … and the accept loop is gone: a new connection is refused
    with pytest.raises((urllib.error.URLError, ConnectionError, OSError)):
        _get(server.url + "api/health", timeout=1.0)


def test_shutdown_requires_origin_or_token(tmp_path):
    with _live(_seed(tmp_path), tmp_path / "nomem.db") as server:
        # no Origin header (curl-style script) but a valid token is accepted
        status, payload = _post(server.url + "api/shutdown", token=server.token, origin=None)
        assert status == 200 and payload["status"] == "shutting_down"


# -- token + silent-start log -----------------------------------------------------------------------------

def test_token_is_injected_into_html_only(tmp_path):
    with _live(_seed(tmp_path), tmp_path / "nomem.db") as server:
        assert len(server.token) >= 24 and srv.TOKEN_PLACEHOLDER not in server.render_index()
        _, _, body = _get(server.url)
        assert server.token.encode() in body and b'{{HUD_TOKEN}}' not in body
        assert b'meta name="hud-token"' in body and b"X-HUD-Token" in body and b"Power Off" in body and b"Mask IDs" in body
        _, _, snap = _get(server.url + "api/snapshot")
        assert server.token.encode() not in snap


def test_silent_startup_error_goes_to_hud_log_outside_the_repo(tmp_path, monkeypatch):
    path = write_startup_error("cannot start the HUD: [WinError 10048] port busy")
    assert path == hud_log_path() and path == tmp_path / "hud.log" and path.exists()
    assert "port busy" in path.read_text(encoding="utf-8") and "Cache-Aware Context" not in str(path)  # not inside the repo
    monkeypatch.setenv("CACHE_AWARE_CONTEXT_DB", str(tmp_path / "blocked" / "x.db"))  # parent is a file -> cannot write
    (tmp_path / "blocked").write_text("x", encoding="utf-8")
    assert write_startup_error("unwritable") is None


# -- Desktop shortcut ---------------------------------------------------------------------------------------

def test_shortcut_script_and_environment_carry_no_machine_paths(tmp_path):
    assert "CAC_HUD_LNK" in SHORTCUT_SCRIPT and "WScript.Shell" in SHORTCUT_SCRIPT and "C:" not in SHORTCUT_SCRIPT
    assert shortcut_arguments(port=8765) == "-m cache_aware_context dashboard --open --port 8765"
    assert shortcut_arguments(port=9000).endswith("--port 9000")
    env = shortcut_environment(Path("D:/Desk") / SHORTCUT_NAME, Path("V:/venv/pythonw.exe"), shortcut_arguments(), Path("R:/repo"))
    assert env["CAC_HUD_TARGET"] == str(Path("V:/venv/pythonw.exe")) and env["CAC_HUD_WORKDIR"] == str(Path("R:/repo")) and env["CAC_HUD_ARGS"].startswith("-m cache_aware_context")
    assert "PATH" in env  # the caller's environment is preserved


def test_install_shortcut_runs_powershell_without_shell(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    pythonw = tmp_path / "venv" / "pythonw.exe"
    pythonw.parent.mkdir(parents=True)
    pythonw.write_bytes(b"MZ")  # stand-in for the console-less interpreter
    recorded = {}

    def fake_run(cmd, **kwargs):
        recorded["cmd"], recorded["kwargs"] = cmd, kwargs
        Path(kwargs["env"]["CAC_HUD_LNK"]).write_bytes(b"lnk")
        return subprocess.CompletedProcess(cmd, 0, kwargs["env"]["CAC_HUD_LNK"], "")
    lnk = launcher.install_shortcut(port=8765, desktop=tmp_path / "Desktop", repo_root=tmp_path / "repo", pythonw=pythonw, runner=fake_run)
    assert lnk == tmp_path / "Desktop" / SHORTCUT_NAME and lnk.exists()
    assert recorded["cmd"][:4] == ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass"] and recorded["cmd"][5] == SHORTCUT_SCRIPT
    assert recorded["kwargs"]["shell"] is False and recorded["kwargs"]["timeout"] == launcher.POWERSHELL_TIMEOUT_S
    env = recorded["kwargs"]["env"]
    assert env["CAC_HUD_TARGET"] == str(pythonw) and env["CAC_HUD_WORKDIR"] == str(tmp_path / "repo")
    assert env["CAC_HUD_ARGS"] == "-m cache_aware_context dashboard --open --port 8765" and env["CAC_HUD_ICON"] == str(pythonw) + ",0"
    # pythonw missing -> clean error, PowerShell never started
    with pytest.raises(ShortcutError, match="pythonw"):
        launcher.install_shortcut(port=8765, desktop=tmp_path / "Desktop", repo_root=tmp_path / "repo", pythonw=tmp_path / "missing.exe", runner=fake_run)
    # PowerShell failure -> error with its output
    def failing_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, "", "boom")
    with pytest.raises(ShortcutError, match="boom"):
        launcher.install_shortcut(port=8765, desktop=tmp_path / "Desktop", repo_root=tmp_path / "repo", pythonw=pythonw, runner=failing_run)
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(ShortcutError, match="Windows-only"):
        launcher.install_shortcut(runner=fake_run)


def test_desktop_folder_comes_from_windows_or_falls_back(tmp_path):
    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, "\n" + str(tmp_path / "Redirected Desktop") + "\r\n", "")
    assert launcher.desktop_folder(runner=fake_run) == tmp_path / "Redirected Desktop"
    def broken_run(cmd, **kwargs):
        raise OSError("no powershell")
    assert launcher.desktop_folder(runner=broken_run) == Path.home() / "Desktop"


def test_cli_install_shortcut(capsys, monkeypatch, tmp_path):
    from cache_aware_context import cli
    monkeypatch.setattr("cache_aware_context.launcher.install_shortcut", lambda **kw: (tmp_path / SHORTCUT_NAME) if kw["port"] == 8765 else (_ for _ in ()).throw(ShortcutError("nope")))
    assert cli.main(["install-shortcut", "--port", "8765"]) == 0 and str(tmp_path / SHORTCUT_NAME) in capsys.readouterr().out
    assert cli.main(["install-shortcut", "--port", "9000"]) == 1 and "error: nope" in capsys.readouterr().err
