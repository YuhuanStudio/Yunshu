"""What is announced for a picture, speech, recognition or embedding model comes from the engine that serves it,
and the route takes it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from yunshu_engine import media_facts
from yunshu_engine.image_engine import ImageGenEngine
from yunshu_engine.media_facts import request_parameters
from yunshu_engine.qwen21_image_engine import Qwen21ImageEngine
from yunshu_gateway.routers.audio import TTSRequest
from yunshu_gateway.routers.images import ImageGenerateRequest

SHAPES = {"enum": {"values"}, "range": {"min", "max"}, "boolean": set()}


def _well_formed(params: dict) -> None:
    for name, d in params.items():
        assert SHAPES[d["type"]] <= set(d), name


def _pipeline(tmp_path: Path, cls: str) -> Path:
    path = tmp_path / cls
    path.mkdir()
    (path / "model_index.json").write_text(json.dumps({"_class_name": cls}))
    return path


@pytest.mark.parametrize(
    "cls,engine",
    [
        ("ZImagePipeline", ImageGenEngine),
        ("QwenImage21Pipeline", Qwen21ImageEngine),
    ],
)
def test_pictures_announce_what_their_engine_does(tmp_path, cls, engine):
    params = request_parameters("image", _pipeline(tmp_path, cls), {})
    _well_formed(params)
    configured = engine(str(tmp_path / cls))
    assert params["num_inference_steps"]["default"] == configured.default_steps
    assert ("mask" in params) == engine.supports_mask
    assert ("transparent" in params["background"]["values"]) == (
        engine.supports_transparency
    )
    assert params["input_references"]["max"] == engine.max_references
    assert ("lora" in params) == engine.supports_lora
    assert ("negative_prompt" in params) == configured.supports_negative_prompt
    assert "control_image" not in params  # no ControlNet weights here
    size = params["size"]
    for side in (size["min"], size["max"]):
        ImageGenerateRequest(prompt="p", size=f"{side}x{side}")
    for background in params["background"]["values"]:
        ImageGenerateRequest(prompt="p", background=background)


def test_a_controlnet_beside_the_model_is_announced(tmp_path):
    path = _pipeline(tmp_path, "ZImagePipeline")
    (tmp_path / "my-controlnet.safetensors").write_bytes(b"x")  # beside it
    assert "control_image" in request_parameters("image", path, {})


def test_speech_formats_are_the_ones_the_route_takes(tmp_path):
    params = request_parameters("tts", tmp_path, {"sample_rate": 24000})
    _well_formed(params)
    assert params["sample_rate"]["values"] == [24000]
    for fmt in params["response_format"]["values"]:
        TTSRequest(model="m", input="x", response_format=fmt)
    for speed in (params["speed"]["min"], params["speed"]["max"]):
        TTSRequest(model="m", input="x", speed=speed)


def test_recognition_and_embeddings(tmp_path):
    whisper = tmp_path / "whisper-x"
    heard = request_parameters("asr", whisper, {"model_type": "whisper"})
    _well_formed(heard)
    assert "translate" in heard and media_facts.translates(str(whisper))
    assert "translate" not in request_parameters(
        "asr", tmp_path / "other", {"model_type": "qwen3_asr"}
    )
    vectors = request_parameters("embedding", tmp_path, {"hidden_size": 1024})
    assert vectors["dimensions"] == {
        "type": "range",
        "min": 1,
        "max": 1024,
        "default": 1024,
    }
    assert request_parameters("chat", tmp_path, {}) == {}


def test_a_qwen_controlnet_is_not_announced_for_a_z_image_model(tmp_path):
    path = _pipeline(tmp_path, "ZImagePipeline")
    (tmp_path / "Qwen-Image-Controlnet-Union.safetensors").write_bytes(b"x")
    assert "control_image" not in request_parameters("image", path, {})


def test_a_speech_signature_is_read_without_importing_its_family(tmp_path):
    import sys

    before = {m for m in sys.modules if m.startswith("mlx_audio.tts.models.")}
    path = tmp_path / "Kokoro-82M"
    params = request_parameters("tts", path, {"model_type": "kokoro"})
    assert "language" in params
    assert {m for m in sys.modules if m.startswith("mlx_audio.tts.models.")} == before


async def test_a_hanging_disk_delays_no_list(tmp_path, monkeypatch):
    """The card's disk part is read in the kept answer: once it is there, a list reads nothing."""
    import asyncio
    import time

    import httpx
    from fastapi import FastAPI

    from yunshu_engine import model_card, model_offer
    from yunshu_engine.model_manager import ModelManager
    from yunshu_gateway.registry import _discover_models
    from yunshu_gateway.routers import models

    d = tmp_path / "m" / "chat"
    d.mkdir(parents=True)
    (d / "config.json").write_text('{"model_type": "llama"}')
    (d / "model.safetensors").write_bytes(b"x")

    class Registry:
        model_manager = ModelManager()

    _discover_models(Registry.model_manager, str(tmp_path / "m"))
    app = FastAPI()
    app.state.registry = Registry()
    app.include_router(models.router, prefix="/v1")
    app.include_router(models.litellm_router)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 1)),
        base_url="http://127.0.0.1",
    ) as c:
        assert (await c.get("/v1/models")).json()["data"]

        def hung(*a, **kw):
            time.sleep(5)

        monkeypatch.setattr(model_offer._Kept, "fresh_wait_s", 0.05)
        monkeypatch.setattr(model_offer, "_compute", hung)
        monkeypatch.setattr(model_card, "static_card", hung)
        monkeypatch.setattr(model_card, "_identity_fields", hung)
        started = time.monotonic()
        for path in ("/v1/models", "/model/info", "/v1/models/chat"):
            assert (await c.get(path)).status_code == 200
        assert time.monotonic() - started < 2.0
        await asyncio.sleep(0)
