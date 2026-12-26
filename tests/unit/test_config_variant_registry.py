"""Config-only checks of family hook dispatch under checkpoint geometry changes."""

import copy
import json
from pathlib import Path

import pytest

from yunshu_engine.arch import registry
from yunshu_engine.arch.qwen4.config_gate import normalize_config
from yunshu_engine.exceptions import UnregisteredArchitectureError


@pytest.fixture
def qwen4_config():
    path = Path(__file__).parents[1] / "fixtures" / "qwen4_moe_config.json"
    return json.loads(path.read_text())


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hidden_size", 3072),
        ("num_attention_heads", 48),
        ("head_dim", 128),
        ("num_experts", 32),
        ("layer_types", ["linear_attention", "full_attention"]),
    ],
)
def test_qwen4_geometry_variants_keep_family_hooks(qwen4_config, field, value):
    qwen4_config["text_config"][field] = value
    assert registry.load_hooks(qwen4_config).family == "qwen4"


@pytest.mark.parametrize("bits,group", [(4, 64), (8, 128)])
def test_qwen4_quantization_variants_keep_family_hooks(qwen4_config, bits, group):
    qwen4_config["quantization"] = {"bits": bits, "group_size": group}
    assert registry.load_hooks(qwen4_config).family == "qwen4"


def test_qwen4_head_size_decline_names_property(qwen4_config):
    config = copy.deepcopy(qwen4_config)
    config["text_config"]["head_dim"] = 128
    assert any("head_dim=128" in note for note in normalize_config(config))


def test_unknown_qwen4_architecture_is_explicitly_refused(qwen4_config):
    qwen4_config["model_type"] = "future_qwen"
    qwen4_config["text_config"]["model_type"] = "future_qwen_text"
    qwen4_config["architectures"] = ["Qwen4MoeForConditionalGeneration"]
    with pytest.raises(UnregisteredArchitectureError, match="future_qwen"):
        registry.load_hooks(qwen4_config)
