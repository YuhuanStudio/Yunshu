"""Every speech model type the installed mlx-audio serves is recognised as its kind (B-017: 60 of 99 were not)."""

from __future__ import annotations

import json

import pytest

registry = pytest.importorskip("mlx_audio.registry")

from yunshu_engine.arch.formats import engine_kind  # noqa: E402
from yunshu_engine.model_manager import ModelType, _detect_model_type  # noqa: E402

KINDS = {"tts": "TTS", "stt": "ASR", "sts": "STS"}


def test_every_speech_type_of_the_library_has_its_kind():
    wrong = []
    for library_kind in ("tts", "stt", "sts"):
        for name in sorted(registry.supported_model_types(library_kind)):
            model_type = name.lower().replace("-", "_")
            if engine_kind.chat_library_loads(model_type):
                continue
            expected = KINDS.get(registry.classify_model(model_type))
            got = engine_kind.kind_from_model_type(model_type)
            if expected is not None and got != expected:
                wrong.append((name, expected, got))
    assert wrong == []


@pytest.mark.parametrize(
    ("model_type", "kind"),
    [
        ("sensevoice", "ASR"),
        ("voxtral", "ASR"),
        ("csm", "TTS"),
        ("vibevoice_asr", "ASR"),
    ],
)
def test_the_folder_name_is_not_needed(tmp_path, model_type, kind):
    model = tmp_path / "m"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": model_type}))
    assert _detect_model_type(str(model)) is ModelType[kind]


@pytest.mark.parametrize("model_type", ["glm", "mimo", "llama", "qwen3", "lfm3_audio"])
def test_chat_families_sharing_a_name_stay_chat(model_type):
    assert engine_kind.kind_from_model_type(model_type) is None
