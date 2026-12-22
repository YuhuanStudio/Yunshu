"""The console judges Host by its own listener, whatever the engine binds, and does not pass a caller it
cannot vouch for to the engine as the person at this Mac."""

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_console.app import create_app
from yunshu_gateway.local_operator import local_operator


def _engine() -> FastAPI:
    app = FastAPI()
    app.state.registry = registry()

    @app.get("/v1/who")
    async def who(request: Request):
        return {"operator": local_operator(request)}

    return app


def _console(bind_host: str, peer: str = "127.0.0.1", listener: str = "127.0.0.1"):
    engine = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_engine(), client=("127.0.0.1", 40000)),
        base_url="http://127.0.0.1:8000",
    )
    app = create_app(
        "http://127.0.0.1:8000", client=engine, poll=False, bind_host=bind_host
    )

    async def on_socket(scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            scope = {**scope, "server": (listener, 8100)}
        await app(scope, receive, send)

    return TestClient(on_socket, client=(peer, 50000))


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("YUNSHU_ALLOWED_HOSTS", raising=False)
    monkeypatch.setenv("YUNSHU_HOST", "0.0.0.0")  # the engine is open to the LAN


def test_loopback_console_refuses_a_foreign_name():
    c = _console("127.0.0.1")
    h = {"host": "rebound.example:8100", "origin": "http://rebound.example:8100"}
    assert c.get("/v1/who", headers=h).status_code == 403
    assert c.post("/v1/who", headers=h).status_code == 403


@pytest.mark.parametrize("host", ["127.0.0.1:8100", "localhost:8100", "[::1]:8100"])
def test_direct_local_use_is_the_operator(host):
    c = _console("127.0.0.1")
    assert c.get("/v1/who", headers={"host": host}).json() == {"operator": True}


def test_lan_console_serves_names_but_vouches_only_for_safe_ones():
    c = _console("0.0.0.0")
    r = c.get("/v1/who", headers={"host": "rebound.example:8100"})
    assert r.status_code == 200 and r.json() == {"operator": False}
    r = c.get(
        "/v1/who",
        headers={"host": "127.0.0.1:8100", "origin": "http://rebound.example"},
    )
    assert r.json() == {"operator": False}
    import socket

    own = socket.gethostname()
    for host in ("127.0.0.1:8100", f"{own}:8100"):
        assert c.get("/v1/who", headers={"host": host}).json() == {"operator": True}


def test_lan_browser_still_works_and_stays_remote():
    c = _console("0.0.0.0", peer="192.168.1.20", listener="192.168.1.2")
    r = c.get("/v1/who", headers={"host": "192.168.1.2:8100"})
    assert r.status_code == 200 and r.json() == {"operator": False}
