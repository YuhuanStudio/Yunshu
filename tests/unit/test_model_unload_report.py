"""model-management hardening.

MEDIUM-1: manager.unload_model() discarded the bool from _unload_model_locked and
returned None, so the /v1/models/unload route always reported {"status":"unloaded"} —
even when the manager REFUSED the unload (a request started in the TOCTOU window between
the router's has_active_requests pre-check and the manager's locked re-check) or the
model was already gone. unload_model now returns the bool; the router 409s on False.

LOW-3: the public GET /v1/models leaked global registry stats (total_entries/
active_owners) to UNauthenticated callers (the gate only fired for a scoped key).

LOW-2: unload didn't resolve aliases/case, so unloading an id that ran chat 404'd.
"""

from __future__ import annotations

import asyncio

from tests.support.gateway_registry import registry
from yunshu_engine import (
    model_manager as MM,  # noqa: N812  # intentional short module alias
)
from yunshu_gateway.routers import (
    models as MODELS,  # noqa: N812  # intentional short module alias
)


def _app(monkeypatch, manager):
    from fastapi.testclient import TestClient

    from yunshu_gateway.main import create_app

    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(registry(), "model_manager", manager)
    return TestClient(create_app())


class _Entry:
    is_loaded = False
    engine = None


class _Manager:
    """Only what the unload route touches; ``unloaded`` is what the locked unload answers."""

    def __init__(self, unloaded):
        self.unloaded, self.asked = unloaded, []

    def resolve_model_id(self, model_id):
        return {"ALIAS": "real-id"}.get(model_id)

    def get_entry(self, model_id):
        return _Entry() if model_id == "real-id" else None

    async def unload_model(self, model_id):
        self.asked.append(model_id)
        return self.unloaded


def test_unload_model_propagates_false():
    mgr = MM.ModelManager.__new__(MM.ModelManager)
    mgr._lock = asyncio.Lock()

    async def _locked(model_id, force=False):
        return False  # refused (active) / already unloaded

    mgr._unload_model_locked = _locked
    assert asyncio.run(mgr.unload_model("m")) is False

    async def _locked_true(model_id, force=False):
        return True

    mgr._unload_model_locked = _locked_true
    assert asyncio.run(mgr.unload_model("m")) is True


def test_router_unload_409s_when_the_manager_refuses_and_200s_when_it_unloaded(
    monkeypatch,
):
    refusing = _Manager(unloaded=False)
    r = _app(monkeypatch, refusing).post("/v1/models/unload/real-id")
    assert r.status_code == 409 and "was not unloaded" in r.text
    ok = _Manager(unloaded=True)
    r = _app(monkeypatch, ok).post("/v1/models/unload/real-id")
    assert (
        r.status_code == 200
        and r.json()["status"] == "unloaded"
        and r.json()["model"] == "real-id"
    )


def test_router_unload_resolves_aliases_and_keeps_the_raw_id_in_the_reply(monkeypatch):
    mgr = _Manager(unloaded=True)
    r = _app(monkeypatch, mgr).post("/v1/models/unload/ALIAS")
    assert (
        r.status_code == 200
        and mgr.asked == ["real-id"]
        and r.json()["model"] == "ALIAS"
    )
    assert (
        _app(monkeypatch, _Manager(True)).post("/v1/models/unload/nope").status_code
        == 404
    )


def test_registry_stats_are_not_public(monkeypatch):
    from fastapi.testclient import TestClient

    from yunshu_gateway.main import create_app

    mgr = MM.ModelManager(max_memory_bytes=None)
    monkeypatch.setattr(registry(), "model_manager", mgr)
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "owner-secret")
    client = TestClient(create_app())
    anonymous = client.get("/v1/models")
    assert anonymous.status_code == 200 and "registry" not in anonymous.json()
    owner = client.get("/v1/models", headers={"Authorization": "Bearer owner-secret"})
    assert owner.status_code == 200 and "registry" in owner.json()


class _LoadManager:
    """Only what POST /v1/models/load touches."""

    def __init__(self):
        self.pinned = []

    def resolve_model_id(self, model_id):
        return {"alias": "real-id"}.get(model_id)

    async def get_engine(self, model_id):
        return object()

    def set_pinned(self, model_id, pinned=True):
        self.pinned.append((model_id, pinned))
        return True


def test_load_with_pin_pins_the_model_and_says_so(monkeypatch):
    # LoadModelRequest.pin was accepted and never read; the model it loaded stayed evictable.
    manager = _LoadManager()
    client = _app(monkeypatch, manager)
    r = client.post("/v1/models/load", json={"model": "alias", "pin": True})
    assert r.status_code == 200 and r.json()["pinned"] is True, r.text
    assert manager.pinned == [("real-id", True)]
    r = client.post("/v1/models/load", json={"model": "real-id"})
    assert r.status_code == 200 and "pinned" not in r.json()
    assert manager.pinned == [("real-id", True)]


def test_load_with_pin_false_releases_the_pin(monkeypatch):
    # The console's Pin in memory button toggles: pin=false must reach the manager (it used to be indistinguishable
    # from "no pin field") and the answer says the model is no longer pinned.
    manager = _LoadManager()
    client = _app(monkeypatch, manager)
    r = client.post("/v1/models/load", json={"model": "alias", "pin": False})
    assert r.status_code == 200 and r.json()["pinned"] is False, r.text
    assert manager.pinned == [("real-id", False)]


def test_manager_set_pinned_marks_the_entry():
    manager = MM.ModelManager.__new__(MM.ModelManager)
    import threading

    manager._sync_lock = threading.Lock()
    manager._entries = {"m": MM.ModelEntry(model_id="m", model_path="/x", estimated_bytes=0)}
    assert manager.set_pinned("m") and manager._entries["m"].is_pinned
    assert manager.set_pinned("m", False) and not manager._entries["m"].is_pinned
    assert manager.set_pinned("nope") is False
