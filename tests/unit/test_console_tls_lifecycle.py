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
