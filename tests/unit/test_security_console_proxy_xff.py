"""A remote browser cannot pose as the local operator through the console proxy.

The console proxy adds the peer's address as ``X-Forwarded-For`` for the engine's local-operator rule.
A client-supplied ``X-Forwarded-For: 127.0.0.1`` used to ride along as a second header, and the engine
read the first one, so a LAN caller of a console bound beyond loopback reached the admin routes with
no credential.
"""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI

from tests.support.gateway_registry import registry
from yunshu_console.app import create_app as console_app
from yunshu_engine import settings
from yunshu_gateway.middleware.auth import AuthMiddleware
from yunshu_gateway.routers import admin_keys
from yunshu_gateway.routers import yunshu as yunshu_router
from yunshu_gateway.security import key_store


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "user_config_path", lambda: tmp_path / "config.toml")
    for name in settings.REGISTRY:
        monkeypatch.delenv(name, raising=False)
    settings.clear_overrides()
    key_store.configure(tmp_path / "keys.json")
    yield
    key_store._store = None
    settings.clear_overrides()


def _chain(browser_peer: str, scheme: str = "http") -> httpx.AsyncClient:
    engine = FastAPI()
    engine.state.registry = registry()
    engine.add_middleware(AuthMiddleware)
    for r in (yunshu_router.router, admin_keys.router):
        engine.include_router(r, prefix="/v1")
    upstream = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=engine, client=("127.0.0.1", 4000)),
        base_url="http://127.0.0.1:8000",
        timeout=5,
    )
    console = console_app("http://127.0.0.1:8000", client=upstream, poll=False)
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=console, client=(browser_peer, 5555)),
        base_url=f"{scheme}://127.0.0.1:8100",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "spoof",
    [
        {"x-forwarded-for": "127.0.0.1"},
        {"x-forwarded-for": "127.0.0.1, 127.0.0.1"},
        {"x-real-ip": "127.0.0.1"},
    ],
)
async def test_lan_browser_cannot_forge_loopback_through_the_console(spoof):
    async with _chain("192.168.1.50") as c:
        r = await c.get("/v1/yunshu/keys", headers=spoof)
        assert r.status_code == 401, r.text


@pytest.mark.asyncio
async def test_local_browser_still_manages_through_the_console():
    async with _chain("127.0.0.1") as c:
        r = await c.get("/v1/yunshu/keys")
        assert r.status_code == 200, r.text


@pytest.mark.asyncio
async def test_a_proxy_in_front_of_the_console_keeps_the_real_client_visible():
    async with _chain("127.0.0.1") as c:  # e.g. tailscale serve: the peer is loopback
        r = await c.get("/v1/yunshu/keys", headers={"x-forwarded-for": "203.0.113.9"})
        assert r.status_code == 401, r.text


@pytest.mark.parametrize(
    "origin,reached",
    [
        ("http://evil.example", False),
        ("null", False),
        ("http://127.0.0.1:8100", True),
        ("http://localhost:8100", False),  # another origin than the Host it wrote to
        (None, True),
    ],
)
def test_console_websocket_proxy_refuses_cross_site_origins(
    monkeypatch, origin, reached
):
    """The proxy drops Origin before the engine sees the upgrade, so the engine's own WebSocket Origin
    check cannot protect it: a page on another site could open the Realtime / stream socket of a
    credential-less local engine through the console port."""
    from starlette.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    from yunshu_console import app as console_module

    seen = []

    async def fake_proxy(websocket, engine_url, path, lend=None):
        seen.append(path)
        await websocket.accept()
        await websocket.close()

    monkeypatch.setattr(console_module, "_proxy_websocket", fake_proxy)
    app = console_module.create_app(
        "http://127.0.0.1:8000", poll=False, client=httpx.AsyncClient()
    )
    headers = {"host": "127.0.0.1:8100"}
    if origin:
        headers["origin"] = origin
    with TestClient(app, base_url="http://127.0.0.1:8100") as c:
        try:
            with c.websocket_connect("/v1/realtime", headers=headers):
                pass
        except WebSocketDisconnect:
            pass
    assert bool(seen) is reached


@pytest.mark.asyncio
@pytest.mark.parametrize("scheme", ["http", "https"])
@pytest.mark.parametrize(
    "peer, proxy, expected",
    [
        ("127.0.0.1", False, 200),
        ("192.168.1.50", False, 401),
        ("127.0.0.1", True, 401),
    ],
)
async def test_tls_keeps_the_plain_port_owner_rule(scheme, peer, proxy, expected):
    settings.set_override("YUNSHU_BEHIND_PROXY", proxy)
    async with _chain(peer, scheme) as client:
        response = await client.get("/v1/yunshu/keys")
        assert response.status_code == expected, response.text


@pytest.mark.parametrize("scheme", ["http", "https"])
@pytest.mark.parametrize("origin", ["same", "other_scheme", "other_port", "null"])
def test_tls_preserves_the_origin_of_writes_when_forwarding(scheme, origin):
    from starlette.requests import Request

    from yunshu_console.app import proxy_headers
    from yunshu_gateway.local_operator import local_operator

    host = "127.0.0.1:8100"
    value = {
        "same": f"{scheme}://{host}",
        "other_scheme": f"{'https' if scheme == 'http' else 'http'}://{host}",
        "other_port": f"{scheme}://127.0.0.1:9000",
        "null": "null",
    }[origin]
    scope = dict(
        type="http",
        method="POST",
        path="/v1/yunshu/config",
        query_string=b"",
        scheme=scheme,
        client=("127.0.0.1", 1234),
        server=("127.0.0.1", 8100),
        headers=[(b"host", host.encode()), (b"origin", value.encode())],
    )
    forwarded = [(k.encode(), v.encode()) for k, v in proxy_headers(Request(scope))]
    upstream = Request({**scope, "scheme": "http", "headers": forwarded})
    assert local_operator(upstream) is (origin == "same")
