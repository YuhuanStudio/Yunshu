"""Graceful shutdown with requests in flight, on a real uvicorn process (vLLM launcher.py shutdown
modes: drain N seconds, or abort at 0). The engine is the scripted one, so this is CPU-only."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

from tests.support.harness_path import harness_path

ROOT = Path(__file__).resolve().parents[2]
from tests.support.bound_listener import reserve_listener


def test_graceful_shutdown_timeout_values():
    from yunshu_cli.serve import graceful_shutdown_timeout as g

    assert g(0) == 0 and g(0.4) == 1 and g(30.0) == 30 and g(-1) == 0


def _warm(port: int) -> None:
    """One chat request through the whole route, awaited: the child imports the route's modules on the first request
    (seconds on a loaded machine) and /health/live does not go through them."""
    r = httpx.post(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        timeout=120,
    )
    assert r.status_code == 200, r.text


def _start(drain: str, delay="0.2", n="15", cold="0"):
    env = {
        **os.environ,
        "YUNSHU_SCRIPTED_COLD_S": cold,
        "YUNSHU_DRAIN_TIMEOUT": drain,
        "PYTHONPATH": os.pathsep.join(
            filter(None, (str(ROOT / "python"), os.environ.get("PYTHONPATH")))
        ),
    }
    env.pop("YUNSHU_AUTH_TOKEN", None)
    listener = reserve_listener()
    port = listener.getsockname()[1]
    p = subprocess.Popen(
        [
            sys.executable,
            str(harness_path("scripted_server.py")),
            str(port),
            delay,
            n,
            str(listener.fileno()),
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        pass_fds=(listener.fileno(),),
    )
    listener.close()
    p.test_port = port
    for _ in range(100):
        if p.poll() is not None:
            raise AssertionError(
                "owned server exited before readiness: "
                + p.stdout.read().decode()[-500:]
            )
        try:
            if (
                httpx.get(f"http://127.0.0.1:{port}/health/live", timeout=1).status_code
                < 500
            ):
                _warm(port)
                return p
        except httpx.HTTPError:
            time.sleep(0.2)
    p.kill()
    raise AssertionError("server did not start: " + p.stdout.read().decode()[-500:])


def test_scripted_child_preserves_isolated_dependency_path(monkeypatch):
    from types import SimpleNamespace

    captured = {}
    process = SimpleNamespace(poll=lambda: None)
    monkeypatch.setenv("PYTHONPATH", "/fixture/isolated-dependencies")

    def popen(cmd, **kwargs):
        captured.update(kwargs)
        return process

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(
        httpx, "get", lambda *args, **kwargs: SimpleNamespace(status_code=200)
    )
    monkeypatch.setattr(httpx, "post", lambda *a, **k: SimpleNamespace(status_code=200))
    assert _start("0") is process
    assert captured["env"]["PYTHONPATH"].split(os.pathsep) == [
        str(ROOT / "python"),
        "/fixture/isolated-dependencies",
    ]


def _stream_then_sigterm(p):
    got = {"text": "", "err": None}

    def run():
        try:
            with httpx.stream(
                "POST",
                f"http://127.0.0.1:{p.test_port}/v1/chat/completions",
                json={
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
                timeout=30,
            ) as r:
                for line in r.iter_lines():
                    got["text"] += line + "\n"
        except Exception as e:  # noqa: BLE001
            got["err"] = e

    t = threading.Thread(target=run)
    t.start()
    deadline = time.time() + 60  # the first tokens; many more are still to come
    while time.time() < deadline and "w0" not in got["text"] and not got["err"]:
        time.sleep(0.05)
    assert "w0" in got["text"], (got, p.poll())
    t0 = time.time()
    p.send_signal(signal.SIGTERM)
    t.join(30)
    return got, time.time() - t0


def test_sigterm_drains_the_in_flight_stream_then_exits():
    p = _start("20")
    try:
        got, _ = _stream_then_sigterm(p)
        assert got["err"] is None, got["err"]
        assert "[DONE]" in got["text"] and '"finish_reason": "stop"' in got["text"]
        assert "w14" in got["text"]
        assert p.wait(30) in (
            0,
            -signal.SIGTERM,
        )  # uvicorn re-raises the captured signal
    finally:
        if p.poll() is None:
            p.kill()


def test_drain_zero_aborts_the_stream_fast():
    p = _start("0")
    try:
        got, took = _stream_then_sigterm(p)
        assert took < 8, took
        assert "w14" not in got["text"]
        p.wait(15)
    finally:
        if p.poll() is None:
            p.kill()


def test_a_slow_first_request_is_absorbed_before_the_test_streams():
    """Under a loaded full run the child's first chat request took longer than the 10 s the test waited for first
    tokens (lazy imports on a busy CPU): readiness now includes one real chat request, so the streamed request that
    follows is already on the warm path (8 s stall injected here; the stream must start without it)."""
    p = _start("0", cold="8")
    try:
        t0 = time.time()
        got, _ = _stream_then_sigterm(p)
        assert "w0" in got["text"]
        assert time.time() - t0 < 7, "the cold stall was not absorbed by readiness"
        p.wait(15)
    finally:
        if p.poll() is None:
            p.kill()


def test_listener_reservation_prevents_a_foreign_bind():

    import pytest

    listener = reserve_listener()
    try:
        with socket.socket() as contender, pytest.raises(OSError):
            contender.bind(listener.getsockname())
    finally:
        listener.close()
