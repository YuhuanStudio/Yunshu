"""A loaded vision model is found however its name is written (H47 C), as the chat route finds it."""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from tests.support.gateway_registry import registry
from yunshu_engine.engine import Engine
from yunshu_engine.model_manager import ModelManager, ModelType
from yunshu_gateway.main import create_app


class _Vlm(Engine):
    has_vision = True

    def __init__(self):
        pass

    async def generate(self, **kw):
        return {"text": "PAGE", "finish_reason": "stop"}


@pytest.mark.parametrize("name", ["Qwen-VL", "qwen-vl", "Org/Qwen-VL", "my-ocr"])
def test_ocr_answers_with_the_named_vision_model(monkeypatch, tmp_path, name):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("YUNSHU_MODEL_ALIASES", '{"my-ocr": "Qwen-VL"}')
    manager = ModelManager(max_memory_bytes=None)
    manager.register_model("Qwen-VL", str(tmp_path), model_type=ModelType.VLM)
    entry = manager.get_entry("Qwen-VL")
    entry.engine = _Vlm()
    monkeypatch.setattr(type(entry), "is_loaded", property(lambda self: True))

    async def get_engine(model):
        assert model == "Qwen-VL"
        return entry.engine

    manager.get_engine = get_engine
    monkeypatch.setattr(registry(), "model_manager", manager)
    png = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(png, "PNG")
    r = TestClient(create_app()).post(
        "/v1/ocr",
        data={"model": name},
        files={"file": ("p.png", png.getvalue(), "image/png")},
    )
    assert r.status_code == 200, r.text
    assert r.json()["model"] == "Qwen-VL" and r.json()["text"] == "PAGE"
