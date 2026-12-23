"""Per-request metadata follows ownership like files / conversations / cancel: a key reads its own, an admin key reads
all, aggregate counts stay readable by every infer key."""

from __future__ import annotations

import time

import httpx
import pytest
from fastapi import FastAPI

from tests.support.gateway_registry import registry as engine_registry
from yunshu_engine import settings
from yunshu_gateway import x_yunshu
from yunshu_gateway.middleware.auth import AuthMiddleware
from yunshu_gateway.routers import mcp as mcp_router
from yunshu_gateway.routers.yunshu import status as status_router
from yunshu_gateway.security import key_store
from yunshu_gateway.tavily.service import TavilyError


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "user_config_path", lambda: tmp_path / "config.toml")
    for name in settings.REGISTRY:
        monkeypatch.delenv(name, raising=False)
    settings.clear_overrides()
    key_store.configure(tmp_path / "keys.json")
    x_yunshu.registry.clear()
    yield
    key_store._store = None
    x_yunshu.registry.clear()
    settings.clear_overrides()


class _Mcp:
    def get_stats(self):
        return {
            "connected_servers": 2,
            "total_tools": 5,
            "servers": [{"name": "files", "url": "http://internal"}],
        }

    def list_tools(self):
        return [{"name": "read_secret"}]

    def get_tools_as_openai(self):
        return []


def _world():
    store = key_store.get_store()
    a, a_secret = store.create("a", ["infer"])
    b, b_secret = store.create("b", ["infer"])
    _, admin_secret = store.create("root", ["admin"])
    app = FastAPI()
    app.state.registry = engine_registry()
    app.state.mcp_client = _Mcp()
    app.add_middleware(AuthMiddleware)
    app.include_router(status_router.router, prefix="/v1")
    app.include_router(mcp_router.router, prefix="/v1")

    def client(secret):
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, client=("203.0.113.5", 1)),
            base_url="http://engine.test",
            headers={"Authorization": f"Bearer {secret}"},
        )

    return a, client(a_secret), client(b_secret), client(admin_secret)


def _finished(actor):
    x_yunshu.registry.record_done(
        {
            "t": time.time(),
            "request_id": f"req-{actor}",
            "model": "m",
            "actor": actor,
            "prompt_tokens": 1,
            "completion_tokens": 1,
        }
    )


@pytest.mark.asyncio
async def test_recent_requests_are_the_callers_own_and_admin_sees_all():
    a, ca, cb, admin = _world()
    _finished(f"key:{a.id}")
    _finished("key:someone-else")
    try:
        mine = (await ca.get("/v1/yunshu/requests/recent")).json()["data"]
        assert [r["request_id"] for r in mine] == [f"req-key:{a.id}"]
        assert (await cb.get("/v1/yunshu/requests/recent")).json()["data"] == []
        assert len((await admin.get("/v1/yunshu/requests/recent")).json()["data"]) == 2
    finally:
        for c in (ca, cb, admin):
            await c.aclose()


@pytest.mark.asyncio
async def test_restricted_recent_does_not_claim_global_drops_are_own():
    _, ca, cb, admin = _world()
    try:
        for i in range(513):
            _finished(f"key:other-{i}")
        mine = (
            await ca.get("/v1/yunshu/requests/recent", params={"after_seq": 0})
        ).json()
        full = (
            await admin.get("/v1/yunshu/requests/recent", params={"after_seq": 0})
        ).json()
        filtered = (
            await admin.get(
                "/v1/yunshu/requests/recent", params={"after_seq": 0, "model": "m"}
            )
        ).json()
        assert mine["missed"] is None
        assert full["missed"] >= 1
        assert filtered["missed"] is None
    finally:
        for c in (ca, cb, admin):
            await c.aclose()


@pytest.mark.asyncio
async def test_status_keeps_counts_but_not_another_keys_rows():
    a, ca, cb, admin = _world()
    info = x_yunshu.RequestInfo("req_live", "POST", "/v1/chat/completions")
    info.scope_state = {"actor": f"key:{a.id}"}
    x_yunshu.registry.add(info)
    _finished(f"key:{a.id}")
    try:
        sa = (await ca.get("/v1/yunshu/status")).json()
        sb = (await cb.get("/v1/yunshu/status")).json()
        # the totals are everyone's
        assert sa["requests"]["active"] == sb["requests"]["active"] == 1
        assert [r["request_id"] for r in sa["requests"]["items"]] == ["req_live"]
        assert sb["requests"]["items"] == [] and sb["last"] is None
        assert sa["last"]["request_id"] == f"req-key:{a.id}"
    finally:
        for c in (ca, cb, admin):
            await c.aclose()


@pytest.mark.asyncio
async def test_mcp_client_names_and_tools_are_admin_only_counts_are_open():
    _, ca, _, admin = _world()
    try:
        st = (await ca.get("/v1/mcp/client/status")).json()
        assert st == {"enabled": True, "connected_servers": 2, "total_tools": 5}
        assert (await ca.get("/v1/mcp/client/tools")).status_code == 403
        assert "servers" in (await admin.get("/v1/mcp/client/status")).json()
        assert (await admin.get("/v1/mcp/client/tools")).json()["tools"] == [
            {"name": "read_secret"}
        ]
    finally:
        await ca.aclose()
        await admin.aclose()


def test_tavily_research_and_logs_follow_the_calling_key():
    from yunshu_gateway.tavily.service import TavilyService

    svc = TavilyService.__new__(TavilyService)
    svc.tasks = {
        "t1": {
            "request_id": "t1",
            "status": "completed",
            "usage": {},
            "_owner": "key:a",
            "_started": 0.0,
        }
    }
    assert svc.research("t1", {"actor": "key:a", "admin": False})["request_id"] == "t1"
    assert svc.research("t1", {"actor": "key:x", "admin": True})["request_id"] == "t1"
    with pytest.raises(TavilyError) as ei:
        svc.research("t1", {"actor": "key:b", "admin": False})
    assert ei.value.status == 404
