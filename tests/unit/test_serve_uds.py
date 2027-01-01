"""`yunshu serve --uds PATH` hands uvicorn a Unix socket instead of host/port."""

from __future__ import annotations

import asyncio
import contextlib
import os
import socket
import stat
import tempfile

from typer.testing import CliRunner

from yunshu_cli import app
from yunshu_engine import settings


def test_serve_uds_passes_uds_to_uvicorn(monkeypatch):
    import uvicorn

    monkeypatch.setenv("YUNSHU_UDS", "")  # restored on teardown (serve exports env)
    # A models dir skips the first-run model picker (which exits 2 without a TTY), whatever
    # settings an earlier test in this process left behind.
    monkeypatch.setenv("YUNSHU_MODELS_DIR", tempfile.mkdtemp(prefix="ysm", dir="/tmp"))
    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: seen.update(kw))
    d = tempfile.mkdtemp(prefix="ys", dir="/tmp")
    path = d + "/s.sock"
    stale = socket.socket(socket.AF_UNIX)
    stale.bind(path)  # a leftover socket file from a crashed run
    stale.close()
    try:
        r = CliRunner().invoke(app, ["serve", "--uds", path])
        assert r.exit_code == 0, r.output
        assert seen["uds"] == path
        assert "host" not in seen and "port" not in seen
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    finally:
        settings.clear_overrides()


def test_serve_default_is_tcp(monkeypatch):
    import uvicorn

    monkeypatch.setenv("YUNSHU_UDS", "")  # restored on teardown (serve exports env)
    # A models dir skips the first-run model picker (which exits 2 without a TTY), whatever
    # settings an earlier test in this process left behind.
    monkeypatch.setenv("YUNSHU_MODELS_DIR", tempfile.mkdtemp(prefix="ysm", dir="/tmp"))
    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: seen.update(kw))
    # A free port: worker servers own the fixed 18990-18999 range during runs.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    try:
        r = CliRunner().invoke(app, ["serve", "--port", str(port)])
        assert r.exit_code == 0, r.output
        assert seen["port"] == port and "uds" not in seen
    finally:
        settings.clear_overrides()


def test_the_listening_socket_is_open_to_its_owner_only():
    import uvicorn

    from yunshu_cli.serve import private_socket

    path = tempfile.mkdtemp(prefix="ys", dir="/tmp") + "/s.sock"
    private_socket(path)

    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    async def run() -> bytes:
        server = uvicorn.Server(
            uvicorn.Config(app, uds=path, lifespan="off", log_level="error")
        )
        task = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.01)
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
        reader, writer = await asyncio.open_unix_connection(path)
        writer.write(b"GET / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
        line = await reader.readline()
        writer.close()
        server.should_exit = True
        await task
        return line

    try:
        assert b"204" in asyncio.run(asyncio.wait_for(run(), 20))
    finally:
        with contextlib.suppress(OSError):
            os.unlink(path)


def test_a_file_that_is_no_socket_is_left_alone(tmp_path):
    from yunshu_cli.serve import private_socket

    note = tmp_path / "notes.txt"
    note.write_text("mine")
    private_socket(str(note))
    assert note.read_text() == "mine"
