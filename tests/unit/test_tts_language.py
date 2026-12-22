"""``language`` reaches the speech model as ``lang_code`` (B-020: Kokoro read every voice as American English)."""

from __future__ import annotations

import pytest

from yunshu_engine import tts_engine


def _model(module):
    return type("Model", (), {"__module__": module})()


PARAMS = {"text", "voice", "lang_code"}


@pytest.mark.parametrize(
    ("language", "voice", "code"),
    [
        ("es", "af_heart", "e"),
        ("Italian", None, "i"),
        ("en-GB", None, "b"),
        (None, "ff_siwis", "f"),
        (None, "bm_george", "b"),
        (None, "alloy", None),
    ],
)
def test_kokoro_takes_the_language_or_the_voices(language, voice, code):
    kwargs = {"voice": voice, "language": language}
    tts_engine._route_language(_model("mlx_audio.tts.models.kokoro"), PARAMS, kwargs)
    assert kwargs.get("lang_code") == code and "language" not in kwargs


def test_kokoro_refuses_a_language_it_has_no_voices_for():
    with pytest.raises(ValueError, match="does not speak"):
        tts_engine._route_language(
            _model("mlx_audio.tts.models.kokoro"), PARAMS, {"language": "de"}
        )


def test_a_missing_phonemizer_is_said(monkeypatch):
    def missing(name):
        raise ImportError("No module named 'jieba'")

    monkeypatch.setattr(tts_engine.importlib, "import_module", missing)
    with pytest.raises(ValueError, match="misaki.zh"):
        tts_engine._route_language(
            _model("mlx_audio.tts.models.kokoro"), PARAMS, {"voice": "zf_xiaobei"}
        )


def test_qwen3_tts_takes_the_language_name():
    kwargs = {"language": "zh-CN"}
    tts_engine._route_language(_model("mlx_audio.tts.models.qwen3_tts"), PARAMS, kwargs)
    assert kwargs == {"lang_code": "chinese"}


def test_a_model_without_lang_code_is_left_alone():
    kwargs = {"language": "ja"}
    tts_engine._route_language(_model("mlx_audio.tts.models.csm"), {"text"}, kwargs)
    assert kwargs == {"language": "ja"}
