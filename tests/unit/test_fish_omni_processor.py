"""The Fish Thinker's inputs and converted config, without MLX."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from yunshu_engine.arch import registry
from yunshu_engine.arch.fish_omni.audio_layout import audio_token_count
from yunshu_engine.arch.fish_omni.processor import (
    AUDIO_TOKEN,
    FishThinkerProcessor,
    clip_features,
    expand_audio,
)

PATH = Path(__file__).resolve().parents[2] / "scripts" / "convert_fish_omni.py"
spec = importlib.util.spec_from_file_location("convert_fish_omni", PATH)
convert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert)


def test_each_placeholder_takes_the_slots_of_its_own_clip():
    text = expand_audio(f"a{AUDIO_TOKEN}b{AUDIO_TOKEN}", [2, 1])
    assert text == f"a{AUDIO_TOKEN * 2}b{AUDIO_TOKEN}"
    with pytest.raises(ValueError, match="placeholders"):
        expand_audio("no audio", [3])


def test_features_cover_the_slots_the_text_holds():
    clips = [np.zeros(16000, np.float32), np.ones(4000, np.float32) * 0.1]
    features, mask = clip_features(clips)
    assert features.shape[:2] == (2, 128)
    frames = mask.sum(axis=1)
    assert frames.tolist() == [98, 26]
    assert [audio_token_count(c.size) for c in clips] == [13, 4]
    # silence sits on the calibration floor: (floor + 4) / 4
    assert np.allclose(features[0, :, :98], (-6.558402478694916 + 4) / 4)
    assert not features[1, :, 26:].any()


class Tokenizer:
    def __call__(self, texts, **_):
        ids = [[1] * len(t.split(AUDIO_TOKEN)) for t in texts]
        return {"input_ids": ids, "attention_mask": ids}


def test_the_processor_refuses_images_and_returns_features_for_audio():
    processor = FishThinkerProcessor(Tokenizer())
    with pytest.raises(ValueError, match="not images"):
        processor(text="x", images=[object()])
    out = processor(
        text=AUDIO_TOKEN, audio=[np.zeros(16000, np.float32)], return_tensors="np"
    )
    assert out["input_ids"].shape == (1, 14)
    assert out["feature_attention_mask"].sum() == 98


def test_the_converted_checkpoint_is_served_by_this_arch_and_is_not_an_omni():
    from yunshu_engine.arch.formats.engine_kind import is_omni_config

    source = {
        "model_type": "fish_omni",
        "text_config": {"vocab_size": 10, "rope_parameters": {"rope_type": "default"}},
        "audio_encoder_config": {"d_model": 4},
        "audio_pad_token_id": 7,
        "eos_token_id": 8,
        "pad_token_id": 9,
    }
    config = convert.served_config(source, {"group_size": 64, "bits": 4})
    assert registry.resolve(config["model_type"]) == "fish_omni"
    assert registry.resolve(config["text_config"]["model_type"]) == "qwen35"
    assert registry.is_spec_model_type(config["model_type"])
    assert not is_omni_config(config)


def test_the_chat_template_gets_an_audio_part():
    template = (
        "{% for item in c %}{%- if false %}{%- elif 'text' in item %}"
        "{{- item.text }}{%- endif %}{% endfor %}"
    )
    from jinja2 import Template

    rendered = Template(convert.audio_chat_template(template)).render(
        c=[{"type": "audio"}, {"type": "text", "text": "hi"}]
    )
    assert rendered == "<|audio_start|><|audio_pad|><|audio_end|>hi"
    with pytest.raises(ValueError):
        convert.audio_chat_template("nothing")
