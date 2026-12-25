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
