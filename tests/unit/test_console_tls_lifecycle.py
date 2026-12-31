"""Exercise the two-server CLI without binding real ports or loading MLX."""

import asyncio
from types import SimpleNamespace

import uvicorn

from yunshu_console import app, cli, https


def test_a_tls_bind_race_keeps_http_running(monkeypatch, tmp_path, capsys):
    application = SimpleNamespace(
        state=SimpleNamespace(
            poller=SimpleNamespace(),
            discovery=False,
            engine_url="http://127.0.0.1:18990",
        )
    )
    monkeypatch.setattr(app, "build_from_settings", lambda *a, **kw: application)
    monkeypatch.setattr(cli, "port_busy", lambda *a: False)
    monkeypatch.setattr(
        https, "prepare", lambda *a: tuple(tmp_path / p for p in ("cert", "key", "ca"))
    )
    from yunshu_common import signal_sender

    monkeypatch.setattr(signal_sender, "watch", lambda *a: None)
    servers = []

    class Base:
        def __init__(self, config):
            self.config = config
            self.started = False
            self.should_exit = False
            servers.append(self)

        async def startup(self):
            self.started = True

        async def serve(self):
            # Uvicorn does this when bind loses the race with another process.
            raise SystemExit(1)

        async def shutdown(self):
            pass

        def run(self):
            async def cycle():
                await self.startup()
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                await self.shutdown()

            asyncio.run(cycle())

    monkeypatch.setattr(uvicorn, "Server", Base)
    cli.main(["--https-port", "9443", "--no-history"])
    assert servers[-1].started
    assert not getattr(application.state, "https", None)
    assert "HTTPS" in capsys.readouterr().err


def test_sigterm_drains_both_listeners_with_open_websockets(tmp_path):
    import os
    import signal
    import socket
    import ssl
    import subprocess
    import sys
    import time
    from pathlib import Path

    import websockets

    root = Path(__file__).resolve().parents[2]
    ports = []
    for _ in range(2):
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            ports.append(reserve.getsockname()[1])
    worker = tmp_path / "console.py"
    worker.write_text("""
import asyncio
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from fastapi import FastAPI, WebSocket
from yunshu_common import signal_sender
from yunshu_console import app, cli

record = Path(sys.argv[3])
@asynccontextmanager
async def lifespan(application):
    with record.open('a') as output:
        output.write('started,')
    yield
    with record.open('a') as output:
        output.write('stopped,')
application = FastAPI(lifespan=lifespan)
application.state.poller = SimpleNamespace()
application.state.discovery = False
application.state.engine_url = 'unused'
@application.websocket('/held')
async def held(ws: WebSocket):
    await ws.accept()
    await ws.send_text('ready')
    await asyncio.Event().wait()
app.build_from_settings = lambda *a, **kw: application
signal_sender.watch = lambda *a, **kw: None
cli.main(['--host', '127.0.0.1', '--port', sys.argv[1], '--https-port', sys.argv[2], '--no-history', '--log-level', 'error'])
""")
    record = tmp_path / "lifespan"
    proc = subprocess.Popen(
        [sys.executable, str(worker), *(str(p) for p in ports), str(record)],
        env={
            **os.environ,
            "HOME": str(tmp_path),
            "PYTHONPATH": str(root / "python"),
            "YUNSHU_CONSOLE_DRAIN_TIMEOUT": "0",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    async def connect(scheme, port, **kwargs):
        until = time.monotonic() + 10
        while True:
            try:
                return await websockets.connect(
                    f"{scheme}://127.0.0.1:{port}/held", **kwargs
                )
            except OSError:
                if time.monotonic() >= until or proc.poll() is not None:
                    raise
                await asyncio.sleep(0.02)

    async def run():
        plain = await connect("ws", ports[0])
        ca = tmp_path / ".yunshu/https/authority.crt"
        secure = await connect(
            "wss", ports[1], ssl=ssl.create_default_context(cafile=str(ca))
        )
        try:
            assert await plain.recv() == await secure.recv() == "ready"
            proc.terminate()
            await asyncio.to_thread(proc.wait, timeout=5)
            assert proc.returncode in (0, -signal.SIGTERM)
            assert record.read_bytes() == b"started,stopped,"
        finally:
            await plain.close()
            await secure.close()

    try:
        asyncio.run(run())
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        proc.communicate(timeout=5)
