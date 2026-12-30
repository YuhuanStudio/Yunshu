"""Speech can start only with explicitly named, local release assets and reference voices."""

import json

import pytest

from yunshu_engine.arch.minicpm_o.voice_assets import VoiceAssets


def test_missing_assets_explain_the_conversion_step(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="convert_minicpm_voice.py"):
        VoiceAssets.read(tmp_path)


def _assets(tmp_path):
    for name in ("flow.safetensors", "causal.safetensors", "zh.safetensors"):
        (tmp_path / name).touch()
    config = {
        "yunshu_speech": {
            "flow": "flow.safetensors",
            "vocoder": "causal.safetensors",
            "voices": {"ZH": "zh.safetensors"},
        }
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    return config


def test_each_asset_and_reference_is_required(tmp_path):
    _assets(tmp_path)
    assets = VoiceAssets.read(tmp_path)
    assert assets.voices == {"zh": tmp_path / "zh.safetensors"}
    assets.voices["zh"].unlink()
    with pytest.raises(ValueError, match="zh.safetensors"):
        VoiceAssets.read(tmp_path)


def test_checkpoint_cannot_follow_a_voice_outside_its_folder(tmp_path):
    config = _assets(tmp_path)
    config["yunshu_speech"]["voices"]["ZH"] = "../outside.wav"
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="outside"):
        VoiceAssets.read(tmp_path)
