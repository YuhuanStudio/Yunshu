"""``detect_model_family`` reads the ordered hints of arch/formats/model_family.py (H-2): equal to the old if-chain on a frozen name grid.

``_old`` is the previous function frozen verbatim as the oracle. The grid covers every label, names that match several (the first wins),
substrings that are labels by accident ("dolphin" contains "phi"), case, the empty name and an unknown name.
"""

from __future__ import annotations

import pytest

from yunshu_engine.model_patches import detect_model_family


def _old(model_name: str) -> str:
    name_lower = model_name.lower()
    if "deepseek" in name_lower:
        return "deepseek"
    if "qwen" in name_lower:
        return "qwen"
    if "gemma" in name_lower:
        return "gemma"
    if "llama" in name_lower:
        return "llama"
    if "glm" in name_lower:
        return "glm"
    if "mistral" in name_lower or "mixtral" in name_lower:
        return "mistral"
    if "phi" in name_lower:
        return "phi"
    return "generic"


NAMES = [
    "deepseek-v3",
    "DeepSeek-V4-Flash",
    "Qwen2.5-7B",
    "Qwen3.8-27B-oQ4e-mtp",
    "gemma-4-9b",
    "Gemma-4-E2B",
    "llama-3-8b",
    "Llama-3.1",
    "glm-4-9b",
    "GLM-5.3-Flash",
    "mistral-7b",
    "Mixtral-8x7B",
    "phi-3",
    "Phi-4",
    "dolphin-2.9",
    "unknown-model",
    "",
    "x",
    "deepseek-qwen-distill",
    "qwen-glm",
    "mixtral-llama",
    "gemma-phi",
    "glm-mistral",
    "MISTRAL",
    "Qwen",
    "llama-glm",
    "glm-llama",
]


@pytest.mark.parametrize("name", NAMES)
def test_the_hints_equal_the_old_if_chain(name):
    assert detect_model_family(name) == _old(name)
