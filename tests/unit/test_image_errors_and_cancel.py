"""Image requests: a client that leaves stops the picture, a failed stream says so and ends (B-082 M20, M21)."""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_engine.image_engine import ImageGenEngine
from yunshu_gateway.main import create_app


def _engine(steps):
    eng = ImageGenEngine("/models/test-image")
    eng._transformer = object()
    eng._apply_inline_loras = lambda tags: False
    eng._pipeline_steps = steps
    return eng


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)

    def make(eng):
        monkeypatch.setattr(registry(), "engine", eng)
        monkeypatch.setattr(registry(), "model_manager", None)
        return TestClient(create_app())

    return make


def _boom(prompt, **kw):
    yield
    raise RuntimeError("out of luck")


@pytest.mark.usefixtures("without_memory_admission")
def test_a_failed_stream_names_the_error_and_ends(client):
    r = client(_engine(_boom)).post(
        "/v1/images/generations/stream",
        json={"model": "test-image", "prompt": "a", "size": "64x64"},
    )
    assert '"error"' in r.text and r.text.rstrip().endswith("data: [DONE]")


@pytest.mark.usefixtures("without_memory_admission")
def test_the_engine_stream_raises_what_failed():
    eng = _engine(_boom)

    async def run():
        async for _ in eng.generate_image_stream("a", width=64, height=64):
            pass

    with pytest.raises(RuntimeError, match="out of luck"):
        asyncio.run(run())


@pytest.mark.usefixtures("without_memory_admission")
def test_a_plain_picture_is_given_the_cancel_event(client):
    seen = {}
    eng = _engine(None)

    async def generate_image(**kw):
        seen.update(kw)
        return b"png"

    eng.generate_image = generate_image
    r = client(eng).post(
        "/v1/images/generations",
        json={"model": "test-image", "prompt": "a", "size": "64x64"},
    )
    assert r.status_code == 200 and seen["cancel_event"] is not None
