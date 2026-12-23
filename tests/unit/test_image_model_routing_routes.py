"""With several image models loaded, the request's `model` picks the engine (not the first of type).

A key authorised for model B must not be served by A: generations, variations and edits all resolve the
engine by the requested id. Driven through the real routes with two ImageGenEngine stand-ins whose output
names the engine that produced it.
"""

from __future__ import annotations

import base64
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_engine.image_engine import ImageGenEngine
from yunshu_gateway.main import create_app

PNG = base64.b64encode(b"not-a-real-png").decode()
ROUTES = {
    "generations": ("/v1/images/generations", {"prompt": "p"}),
    "variations": ("/v1/images/variations", {"image": PNG}),
    "edits": ("/v1/images/edits", {"image": PNG, "prompt": "p"}),
}


def _engine(monkeypatch, tag):
    eng = ImageGenEngine("/models/test-image")
    eng._transformer = object()

    async def generate(*a, **kw):
        return [tag.encode()]

    async def generate_image(*a, **kw):
        return tag.encode()

    async def generate_image_stream(**kw):
        yield {"step": 1, "image": tag.encode(), "is_final": True}

    monkeypatch.setattr(eng, "generate_image", generate_image)
    monkeypatch.setattr(eng, "generate_image_stream", generate_image_stream)
    for name in ("generate", "generate_controlled_image", "inpaint"):
        monkeypatch.setattr(eng, name, generate)
    return eng


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    entries = [
        SimpleNamespace(model_id=tag, engine=_engine(monkeypatch, tag), is_loaded=True)
        for tag in ("img-A", "img-B")
    ]
    monkeypatch.setattr(registry(), "engine", None)
    monkeypatch.setattr(
        registry(), "model_manager", SimpleNamespace(list_entries=lambda: entries)
    )
    return TestClient(create_app())


@pytest.mark.parametrize("name", sorted(ROUTES))
@pytest.mark.parametrize("model", ["img-B", "img-A"])
def test_route_is_served_by_the_requested_image_model(client, name, model):
    path, body = ROUTES[name]
    r = client.post(path, json={**body, "model": model, "size": "256x256", "n": 1})
    assert r.status_code == 200, r.text
    assert base64.b64decode(r.json()["data"][0]["b64_json"]) == model.encode()


@pytest.mark.parametrize("model", ["img-B", "img-A"])
def test_stream_route_is_served_by_the_requested_image_model(client, model):
    r = client.post(
        "/v1/images/generations/stream",
        json={"prompt": "p", "model": model, "size": "256x256"},
    )
    assert r.status_code == 200, r.text
    frames = [
        json.loads(ln[6:])
        for ln in r.text.splitlines()
        if ln.startswith("data: ") and ln != "data: [DONE]"
    ]
    final = next(f for f in frames if f.get("is_final"))
    assert base64.b64decode(final["image"]) == model.encode()


@pytest.mark.parametrize("name", sorted(ROUTES))
def test_registered_unloaded_image_model_loads(monkeypatch, name):
    eng = _engine(monkeypatch, "new")
    entry = SimpleNamespace(model_id="new", engine=None, is_loaded=False)

    async def get_engine(model):
        assert model == "new"
        return eng

    manager = SimpleNamespace(
        list_entries=lambda: [entry],
        get_entry=lambda model: entry,
        get_engine=get_engine,
    )
    monkeypatch.setattr(registry(), "engine", None)
    monkeypatch.setattr(registry(), "model_manager", manager)
    response = TestClient(create_app()).post(
        ROUTES[name][0], json={**ROUTES[name][1], "model": "new", "size": "256x256"}
    )
    assert response.status_code == 200, response.text
    assert base64.b64decode(response.json()["data"][0]["b64_json"]) == b"new"
