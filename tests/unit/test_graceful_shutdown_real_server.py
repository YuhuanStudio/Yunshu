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
from yunshu_verify import hermetic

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
        **hermetic.scrub()[0],
        "YUNSHU_SCRIPTED_COLD_S": cold,
        "YUNSHU_DRAIN_TIMEOUT": drain,
        # the scrub drops it, and the child chooses its device by it: its shutdown commits to the GPU otherwise
        **{k: v for k, v in os.environ.items() if k == "YUNSHU_TEST_CPU"},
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
        env=hermetic.server_env(declared=env),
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
                warm_t = time.time()
                _warm(port)
                warm_s = time.time() - warm_t
                # The cold-stall middleware sleeps COLD_S unconditionally on the first chat
                # request and clears its one-shot flag before the sleep, so readiness that
                # absorbs the stall cannot return faster than COLD_S. A warm shorter than the
                # stall means the stall is still owed to the caller's request. Condition, not
                # wall: the sleep is wall time, load only ever lengthens it.
                if float(cold) > 0 and warm_s < float(cold):
                    p.kill()
                    raise AssertionError(
                        f"readiness did not absorb the {cold}s cold stall "
                        f"(warm took {warm_s:.2f}s)"
                    )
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
    monkeypatch.setenv("YUNSHU_MCP_SERVERS", "private")
    monkeypatch.setenv("OPENAI_API_KEY", "private")

    def popen(cmd, **kwargs):
        captured.update(kwargs)
        return process

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(
        httpx, "get", lambda *args, **kwargs: SimpleNamespace(status_code=200)
    )
    monkeypatch.setattr(httpx, "post", lambda *a, **k: SimpleNamespace(status_code=200))
    assert _start("0") is process
    assert captured["env"]["YUNSHU_DRAIN_TIMEOUT"] == "0"
    assert "private" not in captured["env"].values()
    assert captured["env"]["HOME"] != os.environ["HOME"]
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
    follows is already on the warm path (8 s stall injected here).

    Absorption is proven where it happens: _start checks the warm request took at least the stall (the middleware's
    unconditional sleep is wall time inside readiness — a condition, not a wall). The old hard 7 s bound on the
    stream phase measured the child's starved wall time under -n 8 load instead (12-17 gate run 1, gw2: 8.26 s on a
    stall-free phase — _start had already absorbed the 8 s, the phase itself stretched ~6x on the contended M3):
    a timing flake in the test, not in the server. The stream phase is asserted functionally (first token, clean
    abort), which no load can break."""
    p = _start("0", cold="8")
    try:
        got, _ = _stream_then_sigterm(p)
        assert "w0" in got["text"], got["err"]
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
