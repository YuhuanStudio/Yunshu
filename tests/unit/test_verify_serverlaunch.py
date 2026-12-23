"""serverlaunch.wait_ready / wait_until: the shared readiness wait of the verify tool and the standalone scripts."""

import http.server
import json
import subprocess
import sys
import threading

import pytest

from yunshu_verify import serverlaunch


def _serve(payload: dict | None, status: int = 200):
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(status)
            self.end_headers()
            if payload is not None:
                self.wfile.write(json.dumps(payload).encode())

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_ready_json_and_plain_bodies():
    for payload in ({"ready": True}, None):
        srv, base = _serve(payload)
        try:
            assert serverlaunch.wait_ready(base, timeout=5, poll=0.05) >= 0
        finally:
            srv.shutdown()


def test_not_ready_body_times_out():
    srv, base = _serve({"ready": False})
    try:
        with pytest.raises(serverlaunch.ServerNotReadyError, match="not ready"):
            serverlaunch.wait_ready(base, timeout=0.3, poll=0.05)
    finally:
        srv.shutdown()


def test_error_status_is_not_ready():
    srv, base = _serve(None, status=503)
    try:
        with pytest.raises(serverlaunch.ServerNotReadyError):
            serverlaunch.wait_ready(base, timeout=0.3, poll=0.05)
    finally:
        srv.shutdown()


def test_process_exit_fails_fast():
    p = subprocess.Popen([sys.executable, "-c", "raise SystemExit(3)"])
    p.wait()
    with pytest.raises(serverlaunch.ServerNotReadyError, match="rc=3"):
        serverlaunch.wait_ready("http://127.0.0.1:1", p, timeout=30, poll=0.05)


def test_wait_until_swallows_probe_errors_then_succeeds():
    calls = []

    def check():
        calls.append(1)
        if len(calls) < 3:
            raise OSError("not yet")
        return True

    serverlaunch.wait_until(check, timeout=5, poll=0.01)
    assert len(calls) == 3


def test_readiness_probe_marks_internal_request(monkeypatch):
    seen = {}

    def get(url, timeout, headers):
        seen.update(headers)
        return 200, b'{"ready": true}'

    monkeypatch.setattr(serverlaunch, "http_get", get)
    assert serverlaunch._ready_check("http://127.0.0.1/health/ready")()
    assert seen == {"X-Yunshu-Internal": "1"}


def test_server_readiness_marks_health_and_model_reads(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    from yunshu_verify import target

    server = target.Server.__new__(target.Server)
    server.model_dir = Path("/unused")
    server._env = {"YUNSHU_AUTH_TOKEN": "test-token"}
    server.url = "http://127.0.0.1:12345"
    server.proc = SimpleNamespace(poll=lambda: None)
    server.port = 12345
    server._owns_port = lambda: True
    server._read_effective = lambda: {}
    seen = []

    def get(url, **kwargs):
        seen.append((url, kwargs["headers"]))
        body = (
            {"ready": True}
            if url.endswith("/health/ready")
            else {"data": [{"id": "m"}]}
        )
        return SimpleNamespace(json=lambda: body)

    monkeypatch.setattr(target.httpx, "get", get)
    server.wait_ready(timeout=5)
    assert len(seen) == 2
    # the public readiness route gets no credential, the model list does
    assert {url.rsplit("/", 1)[-1]: headers for url, headers in seen} == {
        "ready": {"X-Yunshu-Internal": "1"},
        "models": {"X-Yunshu-Internal": "1", "Authorization": "Bearer test-token"},
    }
