"""POST /v1/images/edits and /v1/images/variations take multipart/form-data like the OpenAI API
and its SDKs send. They only accepted JSON with a base64 image, so `client.images.edit(image=file,
...)` got a 400 "Input should be a valid dictionary" (found by the real-server route checks, which
use the official SDK)."""

from __future__ import annotations

import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from yunshu_gateway.main import create_app
from yunshu_gateway.routers import images as I  # noqa: E741,N812

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


class FakeImages:
    def __init__(self):
        self.calls = []

    async def generate(self, **kw):
        self.calls.append(kw)
        return [PNG]


@pytest.fixture
def env(monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    eng = FakeImages()
    monkeypatch.setattr(I, "_select_image_engine", lambda _r, manager, model: eng)
    return TestClient(create_app()), eng


def test_edit_multipart_like_the_openai_sdk(env):
    client, eng = env
    r = client.post(
        "/v1/images/edits",
        data={"model": "m", "prompt": "make it blue", "n": "1", "size": "256x256"},
        files={"image": ("a.png", PNG, "image/png")},
    )
    assert r.status_code == 200, r.text
    assert base64.b64decode(r.json()["data"][0]["b64_json"]) == PNG
    call = eng.calls[0]
    assert call["image"] == PNG and call["prompt"] == "make it blue"
    assert (call["width"], call["height"]) == (256, 256)


def test_edit_multipart_array_field(env):
    client, eng = env
    r = client.post(
        "/v1/images/edits",
        data={"prompt": "p", "size": "256x256"},
        files=[("image[]", ("a.png", PNG, "image/png"))],
    )
    assert r.status_code == 200, r.text
    assert eng.calls[0]["image"] == PNG


def _png(size=(8, 8), alpha=None) -> bytes:
    im = Image.new("RGBA" if alpha is not None else "RGB", size, (1, 2, 3))
    if alpha is not None:
        im.putalpha(alpha)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def _edit(client, how, image, mask, **data):
    if how == "multipart":
        files = [
            ("image", ("a.png", image, "image/png")),
            ("mask", ("m.png", mask, "image/png")),
        ]
        return client.post(
            "/v1/images/edits",
            data={"prompt": "p", "size": "256x256", **data},
            files=files,
        )
    b64 = lambda raw: base64.b64encode(raw).decode()
    body = {
        "prompt": "p",
        "size": "256x256",
        "image": b64(image),
        "mask": b64(mask),
        **data,
    }
    return client.post("/v1/images/edits", json=body)


@pytest.mark.parametrize("how", ["multipart", "json"])
def test_an_edit_with_a_mask_reaches_an_engine_that_inpaints(env, how):
    client, eng = env
    eng.supports_mask = True
    image, mask = _png(), _png(alpha=0)
    r = _edit(client, how, image, mask)
    assert r.status_code == 200, r.text
    assert eng.calls[0]["mask"] == mask
    assert eng.calls[0]["denoise_strength"] == 1.0  # the masked area is painted anew


@pytest.mark.parametrize("how", ["multipart", "json"])
def test_a_mask_is_refused_not_applied_to_the_whole_image(env, how):
    client, eng = env
    cases = [
        (False, _png(alpha=0), "not supported"),
        (True, _png(), "transparency"),
        (True, _png((4, 4), alpha=0), "must match"),
        (True, b"not a picture", "Invalid mask"),
    ]
    for supports, mask, why in cases:
        eng.supports_mask = supports
        r = _edit(client, how, _png(), mask)
        assert r.status_code == 400 and why in r.text, (why, r.text)
    assert eng.calls == []


@pytest.mark.parametrize(
    ("field", "value"), [("negative_prompt", "blurry"), ("guidance_scale", 4.0)]
)
def test_a_parameter_a_model_without_guidance_would_ignore_is_refused(
    env, field, value
):
    client, eng = env
    for path, body in (
        ("/v1/images/generations", {"prompt": "p"}),
        ("/v1/images/edits", {"prompt": "p", "image": base64.b64encode(PNG).decode()}),
        ("/v1/images/variations", {"image": base64.b64encode(PNG).decode()}),
    ):
        r = client.post(path, json={**body, field: value})
        assert r.status_code == 400 and field in r.text, (path, r.text)
    assert eng.calls == []


def test_variation_multipart(env):
    client, eng = env
    r = client.post(
        "/v1/images/variations",
        data={"model": "m", "n": "2", "size": "256x256"},
        files={"image": ("a.png", PNG, "image/png")},
    )
    assert r.status_code == 200, r.text
    assert len(eng.calls) == 2 and eng.calls[0]["image"] == PNG


def test_json_body_still_works(env):
    client, eng = env
    r = client.post(
        "/v1/images/edits",
        json={
            "image": base64.b64encode(PNG).decode(),
            "prompt": "p",
            "size": "256x256",
        },
    )
    assert r.status_code == 200, r.text
    assert eng.calls[0]["image"] == PNG


def test_validation_errors_keep_the_openai_shape(env):
    client, _ = env
    r = client.post(
        "/v1/images/edits", data={"size": "256x256"}, files={"image": ("a.png", PNG)}
    )
    err = r.json()["error"]
    assert (
        r.status_code == 400
        and "prompt" in err["message"]
        and err["type"] == "invalid_request_error"
    )
    r = client.post("/v1/images/edits", data={"prompt": "p"})  # no image at all
    assert r.status_code == 400 and "image" in r.json()["error"]["message"]
    r = client.post(
        "/v1/images/variations",
        content=b"{no",
        headers={"content-type": "application/json"},
    )
    assert r.status_code == 400
