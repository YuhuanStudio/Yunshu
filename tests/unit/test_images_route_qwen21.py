"""The image routes carry what Qwen-Image-2.1 needs (SPEC-37): ``background``, further reference images on /edits
(multipart: a repeated ``image`` part; JSON: ``images``) and the engine's own default step count, with Z-Image
requests unchanged (4 steps, no extra arguments the engine did not take before)."""

from __future__ import annotations

import base64
import io
import os

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from tests.support.gateway_registry import registry


def _png(color) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


class _Entry:
    def __init__(self, engine):
        self.is_loaded = True
        self.model_id = "test"
        self.engine = engine


class _Manager:
    def __init__(self, engine):
        self._e = engine

    def list_entries(self):
        return [_Entry(self._e)]

    async def get_engine(self, model):
        return self._e


def _client(monkeypatch, engine_cls):
    os.environ["YUNSHU_AUTH_DISABLED"] = "true"
    engine = engine_cls.__new__(engine_cls)
    calls: list[dict] = []

    async def generate_image(**kw):
        calls.append({"entry": "generate_image", **kw})
        return _png("red")

    async def generate(**kw):
        calls.append({"entry": "generate", **kw})
        return [_png("blue")]

    engine.generate_image = generate_image  # type: ignore[method-assign]
    engine.generate = generate  # type: ignore[method-assign]
    monkeypatch.setattr(registry(), "model_manager", _Manager(engine))
    from yunshu_gateway.main import create_app

    return TestClient(create_app(), raise_server_exceptions=False), calls


@pytest.fixture(autouse=True)
def _auth_env():
    yield
    os.environ.pop("YUNSHU_AUTH_DISABLED", None)


def test_generation_takes_engine_default_steps_and_background(monkeypatch):
    from yunshu_engine.qwen21_image_engine import Qwen21ImageEngine

    client, calls = _client(monkeypatch, Qwen21ImageEngine)
    r = client.post(
        "/v1/images/generations",
        json={"model": "test", "prompt": "a sticker", "background": "transparent"},
    )
    assert r.status_code == 200, r.text
    assert calls[0]["num_inference_steps"] == 40
    assert calls[0]["background"] == "transparent"


def test_z_image_default_steps_stay_four(monkeypatch):
    from yunshu_engine.image_engine import ImageGenEngine

    client, calls = _client(monkeypatch, ImageGenEngine)
    r = client.post("/v1/images/generations", json={"model": "test", "prompt": "a cat"})
    assert r.status_code == 200, r.text
    assert calls[0]["num_inference_steps"] == 4
    r = client.post(
        "/v1/images/generations",
        json={"model": "test", "prompt": "a cat", "num_inference_steps": 8},
    )
    assert calls[1]["num_inference_steps"] == 8


def test_background_is_validated(monkeypatch):
    from yunshu_engine.image_engine import ImageGenEngine

    client, _ = _client(monkeypatch, ImageGenEngine)
    r = client.post(
        "/v1/images/generations",
        json={"model": "test", "prompt": "a cat", "background": "glowing"},
    )
    assert r.status_code == 400  # the gateway maps request validation errors to 400


def test_edits_multipart_collects_every_reference(monkeypatch):
    from yunshu_engine.qwen21_image_engine import Qwen21ImageEngine

    client, calls = _client(monkeypatch, Qwen21ImageEngine)
    r = client.post(
        "/v1/images/edits",
        data={"model": "test", "prompt": "combine", "size": "512x512"},
        files=[
            ("image", ("a.png", _png("red"), "image/png")),
            ("image", ("b.png", _png("green"), "image/png")),
            ("image", ("c.png", _png("blue"), "image/png")),
        ],
    )
    assert r.status_code == 200, r.text
    call = calls[0]
    assert call["image"] == _png("red")
    assert call["images"] == [_png("green"), _png("blue")]
    assert call["num_inference_steps"] == 40


def test_edits_json_images_and_bad_base64(monkeypatch):
    from yunshu_engine.qwen21_image_engine import Qwen21ImageEngine

    client, calls = _client(monkeypatch, Qwen21ImageEngine)
    b64 = lambda b: base64.b64encode(b).decode()  # noqa: E731
    r = client.post(
        "/v1/images/edits",
        json={
            "model": "test",
            "prompt": "combine",
            "size": "512x512",
            "image": b64(_png("red")),
            "images": [b64(_png("green"))],
            "background": "transparent",
        },
    )
    assert r.status_code == 200, r.text
    assert calls[0]["images"] == [_png("green")]
    assert calls[0]["background"] == "transparent"
    r = client.post(
        "/v1/images/edits",
        json={
            "model": "test",
            "prompt": "x",
            "size": "512x512",
            "image": b64(_png("red")),
            "images": ["!!!"],
        },
    )
    assert r.status_code == 400


def _mask() -> str:
    im = Image.new("RGBA", (64, 64), (0, 0, 0, 255))
    im.putpixel((5, 5), (0, 0, 0, 0))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("given", ["nothing", "strength", "mask"])
@pytest.mark.parametrize("family", ["z-image", "qwen"])
def test_an_edit_asks_the_engine_once_and_for_the_right_strength(
    monkeypatch, family, given, stream
):
    """Streamed or not: one place builds the request. An edit by instruction (Qwen) keeps the whole source unless
    a strength is asked for; one that redraws it (Z-Image) takes the route's 0.6; a mask paints anew."""
    from yunshu_engine.image_engine import ImageGenEngine
    from yunshu_engine.qwen21_image_engine import Qwen21ImageEngine

    cls = Qwen21ImageEngine if family == "qwen" else ImageGenEngine
    client, calls = _client(monkeypatch, cls)
    body = {
        "model": "test",
        "prompt": "a hat",
        "image": base64.b64encode(_png("green")).decode(),
        "size": "64x64",
        "stream": stream,
    }
    if given == "strength":
        body["denoise_strength"] = 0.3
    if given == "mask":
        body["mask"] = _mask()
    r = client.post("/v1/images/edits", json=body)
    assert r.status_code == 200, r.text
    assert "error" not in r.text.lower() or not stream, r.text
    assert len(calls) == 1 and calls[0]["entry"] == "generate"
    got = calls[0]
    assert got["prompt"] == "a hat" and got["image"] == _png("green")
    assert ("mask" in got) == (given == "mask")
    default = None if family == "qwen" else 0.6
    assert (
        got.get("denoise_strength")
        == {
            "nothing": default,
            "strength": 0.3,
            "mask": 1.0,
        }[given]
    )
