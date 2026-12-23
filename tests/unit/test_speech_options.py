"""A speech option works or is refused with the reason (B-080): sampling, the voice list, the ASR hint."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from yunshu_engine.asr_engine import _hint_parameter
from yunshu_engine.tts_engine import TTSEngine
from yunshu_gateway.routers.audio import TTSRequest


def _engine(generate, tmp_path=None, **model):
    engine = TTSEngine(str(tmp_path or "m"))
    engine._model = SimpleNamespace(generate=generate, **model)
    return engine


def test_unset_sampling_stays_unset():
    req = TTSRequest(model="m", input="x")
    assert (req.top_k, req.top_p, req.repetition_penalty, req.max_tokens) == (None,) * 4


def test_a_sampling_option_the_model_lacks_is_refused():
    def kokoro(text, voice=None, speed=1.0, **kwargs):
        pass

    engine = _engine(kokoro)
    engine.check_options(top_k=None, temperature=None)
    with pytest.raises(ValueError, match="top_k, repetition_penalty"):
        engine.check_options(top_k=5, repetition_penalty=1.1)

    def qwen(text, voice=None, temperature=0.9, top_k=50, **kwargs):
        pass

    _engine(qwen).check_options(top_k=5, temperature=0.3)


def test_a_custom_voice_model_lists_its_speakers_and_takes_openai_names():
    engine = _engine(lambda **k: None, supported_speakers=["serena", "ryan"])
    assert engine.list_voices() == ["serena", "ryan"]
    assert engine._resolve_voice("alloy") == "serena"
    assert engine._resolve_voice("Ryan") == "Ryan"
    with pytest.raises(ValueError, match="serena, ryan"):
        engine._resolve_voice("bob")


def test_voice_packs_are_listed(tmp_path):
    (tmp_path / "voices").mkdir()
    for name in ("zf_x", "af_alloy"):
        (tmp_path / "voices" / f"{name}.safetensors").write_bytes(b"")
    engine = _engine(lambda **k: None, tmp_path)
    assert engine.list_voices() == ["af_alloy", "zf_x"]


def test_the_hint_goes_by_the_models_name_for_it():
    def whisper(audio, initial_prompt=None):
        pass

    def qwen3(audio, system_prompt=None, **kwargs):
        pass

    assert _hint_parameter(SimpleNamespace(generate=whisper)) == "initial_prompt"
    assert _hint_parameter(SimpleNamespace(generate=qwen3)) == "system_prompt"
    with pytest.raises(ValueError, match="takes no prompt"):
        _hint_parameter(SimpleNamespace(generate=lambda audio, **kw: None))
