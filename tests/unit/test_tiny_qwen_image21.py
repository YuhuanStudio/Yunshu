"""The small Qwen-Image pipeline contains each serving component."""

import json
import os
from pathlib import Path

import pytest

from yunshu_verify import paths
from yunshu_verify.tinyarch.qwen_image21 import tiny_configs


def test_image_config_reduces_components_without_mutating_source():
    source = {
        "text_encoder": {"text_config": {"rope_scaling": {}}, "vision_config": {}},
        "transformer": {},
        "vae": {},
    }
    tiny = tiny_configs(source)
    assert not source["transformer"]
    assert (
        tiny["transformer"]["context_in_dim"]
        == tiny["text_encoder"]["text_config"]["hidden_size"]
    )
    assert tiny["transformer"]["num_layers"] == 2
    assert tiny["text_encoder"]["vision_config"]["depth"] == 2


def test_installed_tiny_image_has_all_components():
    root = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY))
    model = root / "tiny" / "qwen_image21"
    if not (model / "model_index.json").is_file():
        pytest.skip("tiny/qwen_image21 is not installed")
    assert (
        json.loads((model / "model_index.json").read_text())["_class_name"]
        == "QwenImage21Pipeline"
    )
    assert (model / "processor" / "chat_template.jinja").is_file()
    for name in ("transformer", "text_encoder", "vae"):
        assert (model / name / "config.json").is_file()
        assert list((model / name).glob("*.safetensors"))
