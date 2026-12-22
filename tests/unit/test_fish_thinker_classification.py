"""A checkpoint whose only tower is the audio one is loaded with its processor, not as a text model."""

import json

from yunshu_engine.engine_load import LoadMixin
from yunshu_engine.model_card import build_model_card
from yunshu_engine.model_manager import ModelType, _detect_model_type


def checkpoint(path, **extra):
    config = {
        "model_type": "fish_thinker",
        "architectures": ["FishThinkerModel"],
        "text_config": {"model_type": "qwen3_5_moe_text", "hidden_size": 8},
        **extra,
    }
    (path / "config.json").write_text(json.dumps(config))
    return path


def test_an_audio_tower_is_not_a_text_only_checkpoint(tmp_path):
    model = checkpoint(tmp_path, audio_config={"d_model": 4}, audio_token_id=7)
    assert _detect_model_type(str(model)) == ModelType.VLM
    assert not LoadMixin._classified_text_only(model)
    card = build_model_card(model)
    assert card.input_modalities == ["text", "audio"]


def test_without_one_a_text_config_stays_text(tmp_path):
    # not fish_thinker: once another test has registered that class, mlx-vlm alone implements it
    config = {"model_type": "llama", "hidden_size": 8}
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert LoadMixin._classified_text_only(tmp_path)
