"""The console process stops promptly on SIGTERM while a proxied stream is open (real uvicorn, scripted engine)."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

from tests.support.bound_listener import reserve_listener

ROOT = Path(__file__).resolve().parents[2]

ENGINE = """
import asyncio, socket, sys, uvicorn
from fastapi import FastAPI
from starlette.responses import StreamingResponse
app = FastAPI()
@app.get("/health")
async def health():
    return {"status": "ok"}
@app.get("/v1/endless")
async def endless():
    async def gen():
        while True:
            yield b"data: x\\n\\n"
            await asyncio.sleep(0.1)
    return StreamingResponse(gen(), media_type="text/event-stream")
s = socket.socket(fileno=int(sys.argv[1]))
uvicorn.Server(uvicorn.Config(app, log_level="error")).run(sockets=[s])
"""


def _env(tmp_path):
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            filter(None, (str(ROOT / "python"), os.environ.get("PYTHONPATH")))
        ),
        "YUNSHU_CONSOLE_DB": str(tmp_path / "h.sqlite"),
        "YUNSHU_CONSOLE_DRAIN_TIMEOUT": "1",
        "HOME": str(tmp_path),
    }
    for n in ("YUNSHU_AUTH_TOKEN", "YUNSHU_CONSOLE_ENGINE_TOKEN"):
        env.pop(n, None)
    return env


def _spawn(args, env, listener):
    return subprocess.Popen(
        args,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        pass_fds=(listener.fileno(),),
    )


def _wait_http(url, p):
    for _ in range(150):
        assert p.poll() is None, p.stdout.read().decode()[-500:]
        try:
            if httpx.get(url, timeout=1).status_code < 500:
                return
        except httpx.HTTPError:
            time.sleep(0.2)
    raise AssertionError("not up: " + url)


def test_sigterm_with_an_open_stream_ends_the_console_within_the_grace(tmp_path):
    env = _env(tmp_path)
    el = reserve_listener()
    eport = el.getsockname()[1]
    engine = _spawn([sys.executable, "-c", ENGINE, str(el.fileno())], env, el)
    el.close()
    cl = reserve_listener()
    cport = cl.getsockname()[1]
    cl.close()
    console = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "yunshu_console",
            "--engine",
            f"http://127.0.0.1:{eport}",
            "--port",
            str(cport),
            "--no-history",
            "--log-level",
            "warning",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_http(f"http://127.0.0.1:{eport}/health", engine)
        _wait_http(f"http://127.0.0.1:{cport}/console/", console)
        got = {"n": 0}

        def stream():
            try:
                with httpx.stream(
                    "GET", f"http://127.0.0.1:{cport}/v1/endless", timeout=30
                ) as r:
                    for _ in r.iter_bytes():
                        got["n"] += 1
            except httpx.HTTPError:
                pass

        t = threading.Thread(target=stream, daemon=True)
        t.start()
        deadline = time.time() + 30
        while got["n"] == 0 and time.time() < deadline:
            time.sleep(0.05)
        assert got["n"] > 0, "the stream never started"
        t0 = time.time()
        console.send_signal(signal.SIGTERM)
        try:
            console.wait(timeout=8)
        except subprocess.TimeoutExpired:
            raise AssertionError("console ignored SIGTERM with a stream open") from None
        assert time.time() - t0 < 6
    finally:
        for p in (console, engine):
            if p.poll() is None:
                p.kill()
            p.wait()
            p.stdout.close()
