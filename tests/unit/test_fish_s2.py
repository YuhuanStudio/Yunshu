"""S2 Pro: its licence line, and what the engine must not assume about it."""

import json
import types

from yunshu_engine.fish_notice import fish_audio_notice
from yunshu_engine.speech_traits import speech_traits
from yunshu_engine.tts_engine import TTSEngine


def test_the_research_licence_is_named_as_non_commercial(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "fish_qwen3_omni"}))
    (tmp_path / "LICENSE.md").write_text("# FISH AUDIO RESEARCH LICENSE AGREEMENT\n")
    text = fish_audio_notice(tmp_path)
    assert "Research License" in text and "non-commercial use only" in text


def test_its_voice_argument_names_no_voice():
    traits = speech_traits("fish_qwen3_omni")
    assert not traits.named_voices and traits.stream_keeps_state

    def generate(text, voice=None, stream=False):
        yield None

    engine = TTSEngine.__new__(TTSEngine)
    engine._model = types.SimpleNamespace(
        generate=generate,
        config=types.SimpleNamespace(model_type="fish_qwen3_omni"),
    )
    assert engine.has_named_voices is False


def test_no_voice_description_is_made_up_for_s2():
    """The route writes one from the voice name unless the engine says no; S2 speaks such a description aloud."""
    from types import SimpleNamespace

    from yunshu_engine.tts_engine import TTSEngine

    engine = TTSEngine.__new__(TTSEngine)
    engine._model = SimpleNamespace(
        config=SimpleNamespace(model_type="fish_qwen3_omni")
    )
    assert engine.takes_default_instruct is False


def test_the_reference_reaches_a_model_as_it_takes_it(tmp_path, monkeypatch):
    """S2 Pro wants samples and failed with ``'str' object has no attribute 'ndim'``; Drama-3 reads the file itself."""
    import sys
    from types import ModuleType, SimpleNamespace

    from yunshu_engine.tts_engine import _reference

    utils = ModuleType("mlx_audio.utils")
    utils.load_audio = lambda path, sample_rate, volume_normalize: (path, sample_rate)
    monkeypatch.setitem(sys.modules, "mlx_audio.utils", utils)
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF")
    plain = SimpleNamespace(sample_rate=44100)
    keeps = SimpleNamespace(sample_rate=44100, preserve_ref_audio_path=True)
    assert _reference(plain, str(wav)) == (str(wav), 44100)
    assert _reference(keeps, str(wav)) == str(wav)
    assert _reference(plain, str(tmp_path / "no.wav")) == str(tmp_path / "no.wav")
