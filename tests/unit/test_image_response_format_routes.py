"""variations and edits honour response_format: "url" answers a data URL, the default answers b64_json
(both once validated the value and always returned b64_json, so a client keying on `url` got a 200 without it)."""

from __future__ import annotations

import base64

import pytest
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_engine.image_engine import ImageGenEngine
from yunshu_gateway.main import create_app

PNG = base64.b64encode(b"not-a-real-png").decode()
OUT = base64.b64encode(b"png").decode()
ROUTES = {
    "variations": ("/v1/images/variations", {"image": PNG, "size": "256x256"}),
    "edits": ("/v1/images/edits", {"image": PNG, "prompt": "p", "size": "256x256"}),
}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    eng = ImageGenEngine("/models/test-image")
    eng._transformer = object()

    async def generate(*a, **kw):
        return [b"png"]

    for name in ("generate", "generate_controlled_image", "inpaint"):
        monkeypatch.setattr(eng, name, generate)
    monkeypatch.setattr(registry(), "engine", eng)
    monkeypatch.setattr(registry(), "model_manager", None)
    return TestClient(create_app())


@pytest.mark.parametrize("name", sorted(ROUTES))
def test_url_format_answers_a_data_url(client, name):
    path, body = ROUTES[name]
    r = client.post(path, json={**body, "response_format": "url"})
    assert r.status_code == 200, r.text
    assert r.json()["data"] == [{"url": f"data:image/png;base64,{OUT}"}]


@pytest.mark.parametrize("name", sorted(ROUTES))
def test_default_format_answers_b64_json(client, name):
    path, body = ROUTES[name]
    r = client.post(path, json=body)
    assert r.status_code == 200, r.text
    assert r.json()["data"] == [{"b64_json": OUT}]
