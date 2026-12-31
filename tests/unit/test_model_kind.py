"""A model's kind (llm / vlm / omni) comes from engine capabilities, never from the engine's class name."""

from types import SimpleNamespace

import pytest

from tests.support.gateway_registry import registry
from yunshu_engine.model_manager import ModelType, _detect_model_type, model_kind


class Engine:  # a class name that used to decide the kind
    has_vision = False
    _has_audio = False


class SomethingElse:
    has_vision = True
    _has_audio = False


class Plain:
    has_vision = False
    _has_audio = True


class Talker:
    has_vision = True
    _has_audio = True
    _has_speech_out = True


@pytest.mark.parametrize(
    ("model_type", "engine", "kind"),
    [
        (ModelType.LLM, Engine(), "llm"),  # the old class-name rule called this a VLM
        (ModelType.VLM, SomethingElse(), "vlm"),
        (ModelType.LLM, SomethingElse(), "vlm"),  # the engine's own flag wins
        (
            ModelType.VLM,
            Plain(),
            "llm",
        ),  # audio in, no speech out: not omni (Gemma 4 E2B/E4B)
        (ModelType.VLM, Talker(), "omni"),  # a Talker answers in speech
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
    monkeypatch.setattr(registry(), "model_manager", None)
    monkeypatch.setattr(registry(), "engine", engine)
    monkeypatch.setattr(registry(), "display_model_id", "m")
    (row,) = yunshu._models(registry())
    assert row["kind"] == "vlm"
    assert "type" not in row


def test_single_model_row_carries_the_name(monkeypatch):
    """A server started on one model has no manager; the console still needs the name."""
    from yunshu_gateway.routers.yunshu import snapshot as yunshu

    engine = SomethingElse()
    engine.model_name = "MiniCPM-o-5_5-4bit"
    engine.is_loaded = True
    monkeypatch.setattr(registry(), "model_manager", None)
    monkeypatch.setattr(registry(), "engine", engine)
    monkeypatch.setattr(registry(), "display_model_id", None)
    (row,) = yunshu._models(registry())
    assert row["id"] == "MiniCPM-o-5_5-4bit"
    assert row["display_name"] == "MiniCPM-o 5.5"


def test_status_row_names_a_retrieval_checkpoint_by_what_it_is(monkeypatch, tmp_path):
    """Qwen3-Embedding loads through the LLM engine (kind llm); the status row says embedding, from the checkpoint."""
    import json

    from yunshu_gateway.routers.yunshu import snapshot as yunshu

    d = tmp_path / "Qwen3-Embedding-0.6B"
    d.mkdir()
    (d / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "architectures": ["Qwen3ForCausalLM"],
                "hidden_size": 8,
            }
        )
    )
    (d / "model.safetensors").write_bytes(b"x")
    entry = SimpleNamespace(
        model_id="Qwen3-Embedding-0.6B",
        model_path=str(d),
        model_type=ModelType.LLM,
        engine=None,
        is_loaded=False,
        is_loading=False,
        is_pinned=False,
        estimated_bytes=0,
        last_access=0.0,
        load_error=None,
        waits_for=None,
    )
    manager = SimpleNamespace(
        list_entries=lambda: [entry],
        effective_keep_alive=lambda e: None,
        expires_in=lambda e: None,
    )
    monkeypatch.setattr(registry(), "model_manager", manager)
    (row,) = yunshu._models(registry())
    assert row["kind"] == "embedding"
    assert row["display_name"] == "Qwen3 Embedding 0.6B"
    assert row["card_kind"] == "embedding"  # the row says what the model is


def test_an_audio_codec_is_not_a_chat_model(tmp_path):
    """B-543: SNAC's config names no model_type; its codec shape says it writes no text."""
    d = tmp_path / "snac_24khz"
    d.mkdir()
    (d / "config.json").write_text(
        '{"sampling_rate": 24000, "encoder_rates": [2], "decoder_rates": [2], "codebook_size": 4096}'
    )
    assert _detect_model_type(str(d)) is ModelType.ENCODER
