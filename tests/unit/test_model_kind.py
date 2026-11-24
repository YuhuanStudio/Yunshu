"""A model's kind (llm / vlm / omni) comes from engine capabilities, never from the engine's class name."""

from types import SimpleNamespace

import pytest

from yunshu_engine.model_manager import ModelType, model_kind


class Engine:  # a class name that used to decide the kind
    has_vision = False
    _has_audio = False


class SomethingElse:
    has_vision = True
    _has_audio = False


class Plain:
    has_vision = False
    _has_audio = True


@pytest.mark.parametrize(
    ("model_type", "engine", "kind"),
    [
        (ModelType.LLM, Engine(), "llm"),  # the old class-name rule called this a VLM
        (ModelType.VLM, SomethingElse(), "vlm"),
        (ModelType.LLM, SomethingElse(), "vlm"),  # the engine's own flag wins
        (ModelType.VLM, Plain(), "omni"),
        (ModelType.STS, None, "omni"),
        (ModelType.VLM, None, "vlm"),  # unloaded: the load-time classification
        (ModelType.LLM, None, "llm"),
        (ModelType.OCR, None, "ocr"),
        (ModelType.IMAGE_GEN, SimpleNamespace(), "image_gen"),
    ],
)
def test_model_kind_follows_capabilities(model_type, engine, kind):
    assert model_kind(model_type, engine) == kind


def test_single_model_row_has_kind_and_no_class_name(monkeypatch):
    from yunshu_gateway.routers.yunshu import snapshot as yunshu

    engine = SomethingElse()
    engine.model_name = "m"
    engine.is_loaded = True
    monkeypatch.setattr(yunshu, "get_model_manager", lambda: None)
    monkeypatch.setattr(yunshu, "get_engine", lambda: engine)
    monkeypatch.setattr(yunshu, "get_display_model_id", lambda: "m")
    (row,) = yunshu._models()
    assert row["kind"] == "vlm"
    assert "type" not in row
