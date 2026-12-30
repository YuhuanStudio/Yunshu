"""Conversion publishes a complete asset set before pointing the checkpoint at it."""

import importlib.util
import json
from pathlib import Path

import pytest

from yunshu_engine.arch.minicpm_o.voice_assets import VoiceAssets

SPEC = importlib.util.spec_from_file_location(
    "voice_converter", Path(__file__).parents[2] / "scripts/convert_minicpm_voice.py"
)
converter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(converter)


def test_conversion_manifest_preserves_model_config_and_publishes_local_files(
    tmp_path, monkeypatch
):
    (tmp_path / "config.json").write_text(
        json.dumps({"tts_config": {"hidden_size": 8}})
    )

    def convert(source, out):
        for name in (
            "flow.safetensors",
            "causal_hift.safetensors",
            "zh.safetensors",
            "en.safetensors",
            "zh.wav",
            "en.wav",
        ):
            (out / name).write_bytes(b"tiny fixture")
        assert (
            json.loads((tmp_path / "config.json").read_text()).get("yunshu_speech")
            is None
        )
        return {"flow.pt": "test-digest"}

    monkeypatch.setattr(converter, "_convert", convert)
    converter.convert(tmp_path / "source", tmp_path)
    assets = VoiceAssets.read(tmp_path)
    assert set(assets.voices) == set(assets.references) == {"en", "zh"}
    assert assets.flow.parent == assets.voices["en"].parent
    assert json.loads((tmp_path / "config.json").read_text())["tts_config"] == {
        "hidden_size": 8
    }
    original = (tmp_path / "config.json").read_bytes()

    def failed(source, out):
        (out / "flow.safetensors").write_bytes(b"unfinished")
        raise ValueError("vocoder missing")

    monkeypatch.setattr(converter, "_convert", failed)
    with pytest.raises(ValueError, match="vocoder missing"):
        converter.convert(tmp_path / "source", tmp_path)
    assert (tmp_path / "config.json").read_bytes() == original
    assert VoiceAssets.read(tmp_path).flow.read_bytes() == b"tiny fixture"
