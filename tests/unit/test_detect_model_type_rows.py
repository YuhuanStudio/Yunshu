"""One test row per classification rule in arch/formats/engine_kind (the tables _detect_model_type is driven by).

The tables replaced a ~120-line chain of model_type / name substring tests; equivalence was checked on a 12k-case
differential against the old function when they landed. These rows pin each rule and the order between them.
"""

from __future__ import annotations

import json

import pytest

from yunshu_engine.arch.formats import engine_kind as ek
from yunshu_engine.model_manager import ModelType, _detect_model_type


def _dir(tmp_path, name, config=None):
    p = tmp_path / name
    p.mkdir()
    if config is not None:
        (p / "config.json").write_text(json.dumps(config))
    return str(p)


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("vae-x", "IMAGE_GEN"),
        ("depth-anything", "IMAGE_GEN"),
        ("foo-tts", "TTS"),
        ("voice-x", "TTS"),
        ("asr-x", "ASR"),
        ("whisper-l", "ASR"),
        ("omni-x", "VLM"),
        ("vlm-a", "VLM"),
        ("z-image-turbo", "IMAGE_GEN"),
        ("wan2.2", "VIDEO"),
        ("plain", "LLM"),
        ("tts-vision", "TTS"),  # earlier rule wins
    ],
)
def test_checkpoint_without_config_is_classified_by_directory_name(
    tmp_path, name, kind
):
    assert _detect_model_type(_dir(tmp_path, name)) is ModelType[kind]


@pytest.mark.parametrize(
    ("model_type", "archs", "name", "kind"),
    [
        ("whisper", [], "m", "ASR"),
        ("qwen3_asr", [], "m", "ASR"),
        ("kokoro", [], "m", "TTS"),
        ("x_tts_y", [], "m", "TTS"),
        ("speech_to_text_z", [], "m", "ASR"),
        ("deepfilter_x", [], "m", "STS"),
        ("ti2v", [], "m", "VIDEO"),
        ("text_to_video_q", [], "m", "VIDEO"),
        ("unknown", ["SpeechTextForTTS"], "m", "TTS"),
        ("unknown", ["SpeechTextRecognition"], "m", "ASR"),
        ("unknown", ["FooTTSModel"], "m", "TTS"),
        ("unknown", ["Transformer2DModel"], "m", "IMAGE_GEN"),
        ("unknown", [], "ltx-video-2", "VIDEO"),
        ("glm_ocr", [], "m", "OCR"),
        ("unknown", ["GlmOcrModel"], "m", "OCR"),
        ("unknown_xyz", [], "foo-ocr", "OCR"),  # unsupported type: the name decides
        ("unknown_xyz", [], "sts-foo", "STS"),
        ("unknown_xyz", [], "m", "LLM"),
        ("llama", [], "m", "LLM"),
    ],
)
def test_config_rules(tmp_path, model_type, archs, name, kind):
    path = _dir(tmp_path, name, {"model_type": model_type, "architectures": archs})
    assert _detect_model_type(path) is ModelType[kind]


def test_every_table_kind_is_a_model_type():
    rules = (
        *ek.NAME_RULES_NO_CONFIG,
        *ek.NAME_RULES_UNSUPPORTED,
        *ek.TYPE_KEYWORD_RULES,
    )
    for _keywords, kind in rules:
        assert kind in ModelType.__members__
