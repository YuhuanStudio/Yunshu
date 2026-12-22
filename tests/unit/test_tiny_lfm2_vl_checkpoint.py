"""Verify the real-file D1 tiny when present."""

import json
import os
from pathlib import Path

import pytest

from yunshu_verify import paths
from yunshu_verify.tinyckpt import read_headers


def test_lfm2_vl_tiny_has_text_and_vision_weights():
    root = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY))
    model = root / "tiny" / "lfm2_vl"
    if not (model / "model.safetensors").is_file():
        pytest.skip("tiny/lfm2_vl is not installed")
    cfg = json.loads((model / "config.json").read_text())
    headers = read_headers(model)
    assert cfg["model_type"] == "lfm2_vl"
    assert cfg["text_config"]["num_hidden_layers"] == 3
    assert any(k.startswith("language_model.model.layers.2.") for k in headers)
    assert any(k.startswith("vision_tower.encoder.layers.1.") for k in headers)
