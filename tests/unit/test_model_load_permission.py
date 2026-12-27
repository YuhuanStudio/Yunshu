"""Loading, unloading and pinning models needs the permission of /v1/models/load, however it is asked for; a
caller without it still gets its answer."""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.api_keys_support import H
from yunshu_gateway.middleware.auth import AuthMiddleware
from yunshu_gateway.routers import ollama
from yunshu_gateway.security import key_store


class Manager:
    def __init__(self):
        self.done = []

    def get_entry(self, mid):
        return SimpleNamespace(is_loaded=False)

    def resolve_model_id(self, mid):
        return mid

    async def unload_model(self, mid):
        self.done.append(("unload", mid))

    def set_keep_alive(self, mid, seconds):
        self.done.append(("keep", seconds))


@pytest.fixture
def keys(tmp_path, monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    store = key_store.configure(tmp_path / "keys.json")
    yield {s: H(store.create(s, [s])[1]) for s in ("infer", "admin")}
    key_store._store = None


def _client(manager, **kw):
    app = FastAPI()
    registry = SimpleNamespace(model_manager=manager, loaded=[])

    async def get_engine_for_model(mid):
        manager.done.append(("load", mid))

    registry.get_engine_for_model = get_engine_for_model
    app.state.registry = registry
    app.add_middleware(AuthMiddleware)
    app.include_router(ollama.router)
    return TestClient(app, **kw)


@pytest.mark.parametrize("path", ["/api/generate", "/api/chat"])
def test_the_empty_form_is_a_load_or_unload(keys, path):
    manager = Manager()
    c = _client(manager)
    body = {"model": "m", "messages": []}
    r = c.post(path, json={**body, "keep_alive": 0}, headers=keys["infer"])
    assert r.status_code in (401, 403) and manager.done == []
    r = c.post(path, json={**body, "keep_alive": -1}, headers=keys["infer"])
    assert r.status_code == 200 and manager.done == []  # "ollama run" goes on
    assert c.post(path, json=body, headers=keys["admin"]).status_code == 200
    r = c.post(path, json={**body, "keep_alive": 0}, headers=keys["admin"])
    assert r.status_code == 200
    assert [d[0] for d in manager.done] == ["load", "unload"]


def test_with_no_key_set_only_this_mac_may(monkeypatch, tmp_path):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    key_store.configure(tmp_path / "keys.json")
    body = {"model": "m", "messages": [], "keep_alive": 0}
    manager = Manager()
    lan = _client(manager, client=("192.168.1.9", 5000), base_url="http://192.168.1.2")
    assert lan.post("/api/chat", json=body).status_code in (401, 403)
    here = _client(manager, client=("127.0.0.1", 5000), base_url="http://127.0.0.1")
    assert here.post("/api/chat", json=body).status_code == 200
    assert manager.done == [("unload", "m")]
    key_store._store = None


def test_keep_alive_is_ignored_from_a_caller_who_may_not(keys):
    from yunshu_gateway.x_yunshu import apply_keep_alive

    manager = Manager()
    registry = SimpleNamespace(model_manager=manager)
    for scope, seen in (("infer", []), ("admin", [("keep", float("inf"))])):
        request = SimpleNamespace(
            state=SimpleNamespace(principal=SimpleNamespace(scopes={scope})),
            headers={},
        )
        apply_keep_alive(registry, "m", -1, request)
        assert manager.done == seen
