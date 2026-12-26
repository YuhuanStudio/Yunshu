"""An image request with a field the route does not read is refused by name (B-616): ``strength`` was answered as if
it had been used. ``strength`` itself, diffusers' and vllm-omni's word, is ``denoise_strength``."""

import base64

import pytest

from tests.unit.test_images_route_qwen21 import _client, _png
from yunshu_engine.image_engine import ImageGenEngine

IMAGE = base64.b64encode(_png("green")).decode()
BODIES = {
    "generations": {"prompt": "a hat"},
    "generations/stream": {"prompt": "a hat"},
    "edits": {"prompt": "a hat", "image": IMAGE},
    "variations": {"image": IMAGE},
}


@pytest.fixture(autouse=True)
def _auth(monkeypatch):
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")


@pytest.mark.parametrize("route", sorted(BODIES))
def test_an_unknown_field_is_refused_by_name(monkeypatch, route):
    client, calls = _client(monkeypatch, ImageGenEngine)
    body = {"model": "test", "size": "64x64", "strenght": 0.3, **BODIES[route]}
    r = client.post(f"/v1/images/{route}", json=body)
    assert r.status_code == 400, r.text
    assert "strenght" in r.text
    assert calls == []


@pytest.mark.parametrize("route", ["edits", "variations"])
@pytest.mark.parametrize("form", [False, True])
def test_strength_is_denoise_strength(monkeypatch, route, form):
    client, calls = _client(monkeypatch, ImageGenEngine)
    body = {"model": "test", "size": "64x64", "strength": 0.3, **BODIES[route]}
    if form:
        body.pop("image")
        r = client.post(
            f"/v1/images/{route}",
            data={k: str(v) for k, v in body.items()},
            files={"image": ("a.png", _png("green"), "image/png")},
        )
    else:
        r = client.post(f"/v1/images/{route}", json=body)
    assert r.status_code == 200, r.text
    assert calls[0]["denoise_strength"] == 0.3


def test_both_words_at_once_are_refused(monkeypatch):
    client, calls = _client(monkeypatch, ImageGenEngine)
    body = {"model": "test", "size": "64x64", **BODIES["edits"]}
    r = client.post(
        "/v1/images/edits", json={**body, "strength": 0.3, "denoise_strength": 0.5}
    )
    assert r.status_code == 400 and calls == []
