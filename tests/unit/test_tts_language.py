"""The language reaches the speech model: by the API field, else by the voice, else by the script of the text."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from yunshu_engine import tts_language
from yunshu_engine.tts_engine import TTSEngine
from yunshu_engine.tts_language import lang_code, segments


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
        ("af_heart", "你好", "en", "z"),  # an English reader has no sound for it
        ("af_heart", "Hello", "auto", "a"),
        ("af_heart", "The word for hello is 你好 in Chinese, he said.", None, "a"),
        ("af_heart", "The Japanese particle の means of", None, "a"),
        ("zf_xiaobei", "Hello there", None, "a"),
        ("jf_alpha", "Hello there", None, "a"),
        ("jf_alpha", "東京都", None, "j"),
        ("zf_xiaobei", "我用 iPhone 拍照", None, "z"),
        ("zf_xiaobei", "鮮の味道很好吃我喜歡", None, "z"),
        ("hf_alpha", "नमस्ते", None, "h"),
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
    # what these models took before must keep working: a region or a name becomes the plain code
    assert lang_code("en", "x", "Hello", "en-US") == "en"
    assert lang_code("en", "x", "Hello", "English") == "en"
    # a language the table lacks goes to the model as a code; it says when it has none
    assert lang_code("en", "x", "Hello", "klingon") == "klingon"
    assert lang_code("en_us", "x", "Hello", "en-US") is None
    assert lang_code("EN-US", "x", "Hello", "en") is None


def test_long_text_is_split_below_what_one_segment_can_hold():
    sentence = "今天的天氣很好，我們一起去公園散步。"
    text = sentence * 20
    parts = segments(text, "z").split("\n")
    assert "".join(parts) == text
    assert max(map(len, parts)) <= 80
    assert min(map(len, parts[:-1])) > 40  # short sentences share a segment
    run_on = "字" * 300
    assert "".join(segments(run_on, "z").split("\n")) == run_on
    assert max(map(len, segments(run_on, "z").split("\n"))) <= 80
    spanish = "Hola, esto es una prueba larga de la voz. " * 20
    parts = segments(spanish, "e").split("\n")
    assert max(map(len, parts)) <= 250
    assert " ".join(parts).split() == spanish.split()
    assert segments("你好。\n\n再見。", "z") == "你好。\n再見。"


class _Model:
    sample_rate = 24000

    def __init__(self):
        self.asked: list[str] = []
        self.texts: list[str] = []

    def generate(self, text, voice=None, speed=1.0, lang_code="a", **kwargs):
        self.asked.append(lang_code)
        self.texts.append(text)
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


def test_a_text_spoken_in_parts_keeps_one_language():
    model = _Model()
    engine = _engine(model)
    whole = "今天天氣很好，我們去公園。" * 5 + "Then we went home."
    code = engine.text_language(whole, "zf_xiaobei", None)

    async def go():
        for part in ("今天天氣很好。", "Then we went home."):
            async for _ in engine.synthesize_stream(
                part, voice="zf_xiaobei", lang_code=code
            ):
                pass

    asyncio.run(go())
    assert model.asked == ["z", "z"]


def test_a_long_chinese_request_reaches_the_model_in_segments():
    model = _Model()
    asyncio.run(_engine(model).synthesize("今天天氣很好。" * 40, voice="zf_xiaobei"))
    assert model.texts[0].count("\n") >= 3


def test_a_missing_package_is_named_at_the_end_of_a_stream():
    class Broken(_Model):
        def generate(self, text, voice=None, speed=1.0, lang_code="a", **kwargs):
            raise ImportError("install misaki[ja]")

    async def go():
        return [
            c
            async for c in _engine(Broken()).synthesize_stream(
                "こんにちは", voice="jf_alpha"
            )
        ]

    assert asyncio.run(go())[-1]["missing_package"] == "install misaki[ja]"


def test_numbers_keep_decimal_and_thousands_separators():
    from yunshu_engine.tts_language import _pieces

    assert _pieces("Value 3.14 and 1,000. Next.", 250, 0) == [
        "Value 3.14 and 1,000.",
        " Next.",
    ]


def test_long_digit_runs_split_before_espeak_limit():
    for code in "efhip":
        parts = segments("1234567890" * 20, code).split("\n")
        assert "".join(parts) == "1234567890" * 20
        assert max(map(len, parts)) <= 42  # a digit counts six characters


def test_ignored_language_is_logged_once(caplog):
    from yunshu_engine.tts_language import _log_ignored

    _log_ignored.cache_clear()
    lang_code("auto", None, "hello", "klingon")
    lang_code("auto", None, "hello", "klingon")
    assert caplog.text.count("ignored by this model") == 1


def test_thousands_separator_is_not_a_clause_boundary():
    from yunshu_engine.tts_language import _pieces

    assert _pieces("x" * 240 + " 1,000", 245, 0) == ["x" * 240 + " ", "1,000"]


def test_long_digit_run_among_words_loses_nothing():
    parts = segments("hello " + "1" * 120 + " goodbye", "e").split("\n")
    assert "".join(parts).replace(" ", "") == "hello" + "1" * 120 + "goodbye"
    assert max(len(x) + 5 * sum(c.isdigit() for c in x) for x in parts) <= 250


@pytest.mark.parametrize(
    ("default", "language", "code"),
    [
        ("en", "nl", "nl"),
        ("en", "sv-SE", "sv"),
        ("en", "auto", None),
        ("en_us", "de", "de"),
        ("en_us", "en-US", None),
        ("auto", "nl", None),
    ],
)
def test_languages_outside_the_table_reach_a_model_that_takes_codes(
    default, language, code
):
    assert tts_language.lang_code(default, None, "hi", language) == code


@pytest.mark.parametrize("code", list("efhip"))
def test_dense_numbers_are_split_small_and_never_inside_a_number(code):
    numbers = " ".join(f"{1234567 + i}" for i in range(60))
    lines = tts_language.segments(numbers, code).split("\n")
    assert max(len(x) + 5 * sum(c.isdigit() for c in x) for x in lines) <= 250
    assert " ".join(lines).split() == numbers.split()


def test_a_decimal_point_is_not_a_segment_end():
    text = "啊" * 76 + "約3.14公尺"
    lines = tts_language.segments(text, "z").split("\n")
    assert "".join(lines) == text and any("3.14" in x for x in lines)


def test_a_kanji_sentence_of_a_japanese_reply_stays_japanese():
    assert lang_code("a", "af_heart", "東京都渋谷区", None) == "z"
    said = "こんにちは。住所は次のとおりです。"
    assert lang_code("a", "af_heart", "東京都渋谷区", None, context=said) == "j"
    # Chinese before it does not make it Japanese
    assert lang_code("a", "af_heart", "東京都渋谷区", None, context="你好。") == "z"
