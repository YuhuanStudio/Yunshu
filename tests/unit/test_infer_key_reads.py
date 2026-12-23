"""A key without the admin scope reads what a client needs, not the machine: no host state, no paths, and an event
stream never serves one viewer another's sample."""

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.api_keys_support import H
from tests.support.gateway_registry import registry
from yunshu_gateway.event_hub import Hub, Topic
from yunshu_gateway.middleware.auth import AuthMiddleware
from yunshu_gateway.routers import admin_cache, admin_models, admin_prepare, events
from yunshu_gateway.routers.yunshu import status
from yunshu_gateway.security import key_store

HOST_READS = [
    "/v1/yunshu/memory",
    "/v1/yunshu/host",
    "/v1/yunshu/history",
    "/v1/yunshu/downloads",
    "/v1/yunshu/models/local",
    "/v1/yunshu/cache/tiers",
    "/v1/yunshu/models/m/prepare",
]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    store = key_store.configure(tmp_path / "keys.json")
    app = FastAPI()
    app.state.registry = registry()
    app.add_middleware(AuthMiddleware)
    for r in (
        status.router,
        admin_models.router,
        admin_cache.router,
        admin_prepare.router,
        events.router,
    ):
        app.include_router(r, prefix="/v1")
    c = TestClient(app, client=("192.0.2.9", 5000), base_url="http://192.0.2.2")
    c.keys = {s: H(store.create(s, [s])[1]) for s in ("infer", "admin")}
    yield c
    key_store._store = None


def test_host_reads_need_the_admin_scope(client):
    for path in HOST_READS:
        assert client.get(path, headers=client.keys["infer"]).status_code == 403, path
    assert (
        client.get("/v1/yunshu/memory", headers=client.keys["admin"]).status_code == 200
    )


def test_status_for_a_client_key_is_redacted_and_still_complete(client):
    from yunshu_engine import fallbacks

    fallbacks.reset()
    fallbacks.record("probe_kind", "/Users/someone/secret.txt")
    full = client.get("/v1/yunshu/status", headers=client.keys["admin"]).json()
    mine = client.get("/v1/yunshu/status", headers=client.keys["infer"]).json()
    assert set(mine) == set(full) and full["pid"] and mine["pid"] is None
    assert mine["orphans"] == {} and mine["optimizations"] == {}
    assert mine["fallbacks"] == {} and full["fallbacks"] == {"probe_kind": 1}
    assert mine["models"] == full["models"] and "memory" in mine


def test_a_client_gets_only_client_topics(client):
    r = client.get("/v1/yunshu/events?topics=host,memory", headers=client.keys["infer"])
    assert r.status_code == 403


async def test_each_view_is_sampled_with_its_own_request():
    hub = Hub()

    async def fetch(request):
        return {"seen_by": request.name}

    hub.register(Topic("status", fetch, lambda _p: 0.01))

    async def first_event(name):
        stream = hub.subscribe(
            ["status"], SimpleNamespace(name=name), boot_id="b", view=name
        )
        await anext(stream)  # hello
        frame = await asyncio.wait_for(anext(stream), 2)
        return stream, frame

    admin, a = await first_event("admin")
    other, b = await first_event("key:2")
    assert '"seen_by":"admin"' in a and '"seen_by":"key:2"' in b
    await admin.aclose()
    await other.aclose()
    assert hub.samplers_running() == 0
