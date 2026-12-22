"""The language reaches the speech model: by the API field, else by the voice, else by the script of the text."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from yunshu_engine.tts_engine import TTSEngine
from yunshu_engine.tts_language import lang_code


@pytest.mark.parametrize(
    ("voice", "text", "language", "code"),
    [
        ("af_heart", "Hello", None, "a"),
        ("bf_emma", "Hello", None, "b"),
        ("zf_xiaobei", "你好", None, "z"),
        ("jf_alpha", "こんにちは", None, "j"),
        ("ef_dora", "Hola", None, "e"),
        ("af_heart", "你好，世界", None, "z"),
        ("af_heart", "漢字とかな", None, "j"),
        (None, "Hello", None, "a"),
        ("af_heart", "你好", "en", "a"),
        ("af_heart", "Hello", "en-GB", "b"),
        ("af_heart", "你好", "zh-TW", "z"),
        ("af_heart", "你好", "Chinese", "z"),
    ],
)
def test_kokoro_reads_in_the_language_asked_for(voice, text, language, code):
    assert lang_code("a", voice, text, language) == code


def test_a_language_kokoro_does_not_speak_is_the_callers_error():
    with pytest.raises(ValueError, match="ko"):
        lang_code("a", "af_heart", "text", "ko")


def test_other_models_keep_their_default_unless_asked():
    assert lang_code("auto", "x", "你好", None) is None
    assert lang_code("auto", "x", "你好", "zh") == "chinese"
    assert lang_code("en", "x", "Hallo", "de") == "de"


class _Model:
    sample_rate = 24000

    def __init__(self):
        self.asked: list[str] = []

    def generate(self, text, voice=None, speed=1.0, lang_code="a", **kwargs):
        assert "language" not in kwargs
        self.asked.append(lang_code)
        yield SimpleNamespace(audio=np.zeros(240, dtype=np.float32))


def _engine(model):
    engine = TTSEngine("kokoro-test")
    engine._model = model
    return engine


def test_synthesis_passes_the_language_on():
    model = _Model()
    engine = _engine(model)

    async def go():
        await engine.synthesize("你好", voice="zf_xiaobei", language=None)
        await engine.synthesize("Hello", voice="zf_xiaobei", language="en")
        async for _ in engine.synthesize_stream("你好", voice="zf_xiaobei"):
            pass

    asyncio.run(go())
    assert model.asked == ["z", "a", "z"]
