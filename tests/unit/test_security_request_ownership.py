"""One key cannot see or cancel another key's in-flight request through ``/v1/requests``.

``/v1/cancel`` and ``/v1/active-generations`` already scoped by owner; the ``/v1/requests`` family answered the
same questions for every key (any infer key could list another key's live request ids, then DELETE them).
"""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI

from tests.support.gateway_registry import registry as engine_registry
from yunshu_engine import settings
from yunshu_gateway import x_yunshu
from yunshu_gateway.middleware.auth import AuthMiddleware
from yunshu_gateway.routers.yunshu import requests as requests_router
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


def _world():
    store = key_store.get_store()
    a_rec, a_secret = store.create("a", ["infer"])
    b_rec, b_secret = store.create("b", ["infer"])
    _, admin_secret = store.create("root", ["admin"])
    info = x_yunshu.RequestInfo("req_victim", "POST", "/v1/chat/completions")
    info.scope_state = {"actor": f"key:{a_rec.id}"}
    x_yunshu.registry.add(info)
    app = FastAPI()
    app.state.registry = engine_registry()
    app.add_middleware(AuthMiddleware)
    app.include_router(requests_router.router, prefix="/v1")

    def client(secret):
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, client=("203.0.113.5", 1)),
            base_url="http://engine.test",
            headers={"Authorization": f"Bearer {secret}"},
        )

    return info, client(a_secret), client(b_secret), client(admin_secret)


@pytest.mark.asyncio
async def test_other_keys_request_is_neither_listed_nor_readable_nor_cancellable():
    info, owner, other, admin = _world()
    try:
        listed = [
            r["request_id"] for r in (await other.get("/v1/requests")).json()["data"]
        ]
        assert "req_victim" not in listed
        assert (await other.get("/v1/requests/req_victim")).status_code == 404
        refused = await other.delete("/v1/requests/req_victim")
        assert refused.status_code in (403, 404)
        assert info.cancel_requested is False
    finally:
        x_yunshu.registry.remove(info)


@pytest.mark.asyncio
async def test_owner_and_admin_still_see_and_cancel_it():
    info, owner, other, admin = _world()
    try:
        for who in (owner, admin):
            listed = [
                r["request_id"] for r in (await who.get("/v1/requests")).json()["data"]
            ]
            assert "req_victim" in listed
            assert (await who.get("/v1/requests/req_victim")).status_code == 200
        assert (await owner.delete("/v1/requests/req_victim")).status_code == 200
        assert info.cancel_requested is True
    finally:
        x_yunshu.registry.remove(info)
