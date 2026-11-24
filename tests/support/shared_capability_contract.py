"""Shared helpers of test_capability_contract.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import json


def _write_model(root, name, config, template=""):
    d = root / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps(config))
    if template:
        (d / "chat_template.jinja").write_text(template)
    return d


TEXT_CFG = {
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "max_position_embeddings": 8192,
    "hidden_size": 64,
}

VLM_CFG = {
    "model_type": "qwen2_vl",
    "architectures": ["Qwen2VLForConditionalGeneration"],
    "max_position_embeddings": 8192,
    "vision_config": {"hidden_size": 8},
}
