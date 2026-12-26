"""Console reads need the token, an admin-scope key, or the local operator; /debug/* accepts an admin-scope key."""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI

from tests.support.gateway_registry import registry
from yunshu_console import app as console_module
from yunshu_console.app import create_app as console_app
from yunshu_engine import settings
from yunshu_gateway.middleware.auth import AuthMiddleware
from yunshu_gateway.routers import monitoring
from yunshu_gateway.security import key_store


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "user_config_path", lambda: tmp_path / "config.toml")
    for name in settings.REGISTRY:
        monkeypatch.delenv(name, raising=False)
    settings.clear_overrides()
    key_store.configure(tmp_path / "keys.json")
    # the console reads the key file of this test
    monkeypatch.setattr(console_module, "_KEYS", None)
    monkeypatch.setattr(
        "yunshu_common.keys.default_path", lambda: tmp_path / "keys.json"
    )
    yield
    key_store._store = None
    settings.clear_overrides()


def _engine(request: httpx.Request) -> httpx.Response:
    """An engine keyed by this test's store: the key list is for admins."""
    secret = request.headers.get("authorization", "").removeprefix("Bearer ")
    store = key_store.get_store()
    try:
        scopes = store.authenticate(secret).scopes
    except Exception:
        return httpx.Response(401, json={"error": {"message": "Invalid API key"}})
    if "admin" not in scopes:
        return httpx.Response(403, json={"error": {"message": "needs admin scope"}})
    return httpx.Response(200, json={})


def _console(peer: str) -> httpx.AsyncClient:
    upstream = httpx.AsyncClient(
        transport=httpx.MockTransport(_engine),
        base_url="http://127.0.0.1:8000",
    )
    app = console_app("http://127.0.0.1:8000", client=upstream, poll=False)
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=(peer, 5555)),
        base_url="http://127.0.0.1:8100",
    )


def _h(secret):
    return {"Authorization": f"Bearer {secret}"}


@pytest.mark.asyncio
async def test_console_reads_refuse_an_infer_key_and_accept_admin_and_loopback():
    store = key_store.get_store()
    _, infer = store.create("i", ["infer"])
    _, admin = store.create("a", ["admin"])
    path = "/v1/yunshu/metrics/history"
    async with _console("192.168.1.9") as lan:
        assert (await lan.get(path)).status_code == 401
        assert (await lan.get(path, headers=_h("nope"))).status_code == 401
        r = await lan.get(path, headers=_h(infer))
        assert r.status_code == 403 and "admin" in r.text
        assert (await lan.get(path, headers=_h(admin))).status_code == 200
    async with _console("127.0.0.1") as local:
        assert (await local.get(path)).status_code == 200  # this Mac's own operator


@pytest.mark.asyncio
async def test_debug_routes_accept_an_admin_scope_key_not_an_infer_key(monkeypatch):
    store = key_store.get_store()
    _, infer = store.create("i", ["infer"])
    _, admin = store.create("a", ["admin"])
    app = FastAPI()
    app.state.registry = registry()
    app.add_middleware(AuthMiddleware)
    app.include_router(monitoring.router)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("203.0.113.5", 1)),
        base_url="http://engine.test",
    ) as c:
        assert (await c.get("/debug/system", headers=_h(infer))).status_code in (
            401,
            403,
        )
        r = await c.get("/debug/system", headers=_h(admin))
        assert r.status_code not in (401, 403), r.text
