"""Equivalence: the optimizations registry tables reproduce the pre-move model_optimizations behaviour.

Expected values were captured from ``git show HEAD:python/yunshu_engine/model_optimizations.py`` (before the move)
by calling ``RoPEScalingOptimizer._determine_scaling_type`` and reading ``ModelWarmupManager._WARMUP_PROMPTS``.
"""

from __future__ import annotations

import pytest

from yunshu_engine.arch import formats
from yunshu_engine.model_optimizations import (
    ModelWarmupManager,
    RoPEScalingOptimizer,
    RopeScalingType,
)

# declared rope_scaling name -> strategy, with factor 4.0 and 8192 -> 32768 context (old code)
DECLARED_EXPECTED = {
    "linear": "linear",
    "dynamic": "dynamic_ntk",
    "dynamic_ntk": "dynamic_ntk",
    "ntk": "dynamic_ntk",
    "yarn": "yarn",
    "longrope": "longrope",
    "llama3": "llama3",
    "su": "llama3",
    "longrope_scaling": "longrope",
    "unknown": "linear",
    "": "dynamic_ntk",
}

# no declared type: inferred from (original, target, factor) (old code)
INFERRED_CASES = [
    ((8192, 8192, 1.0), "none"),
    ((8192, 32768, 1.5), "linear"),
    ((8192, 32768, 3.0), "dynamic_ntk"),
    ((8192, 65536, 8.0), "yarn"),
    ((8192, 4096, 8.0), "none"),
]

# warmup prompts per family (old ModelWarmupManager._WARMUP_PROMPTS)
WARMUP_EXPECTED = {
    "qwen": [
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>",
        "<|im_start|>user\nHello<|im_end|>",
    ],
    "llama": [
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\nYou are a helpful assistant.<|eot_id|>",
    ],
    "deepseek": ["<｜begin▁of▁sentence｜>"],
    "gemma": ["<start_of_turn>user\nHello<end_of_turn>"],
    "generic": ["Hello"],
}


@pytest.mark.parametrize(("declared", "expected"), list(DECLARED_EXPECTED.items()))
def test_declared_rope_scaling_matches_old_mapping(
    declared: str, expected: str
) -> None:
    got = RoPEScalingOptimizer._determine_scaling_type(declared, 8192, 32768, 4.0)
    assert got == RopeScalingType(expected)


@pytest.mark.parametrize(("args", "expected"), INFERRED_CASES)
def test_inferred_rope_scaling_matches_old_code(
    args: tuple[int, int, float], expected: str
) -> None:
    got = RoPEScalingOptimizer._determine_scaling_type("", *args)
    assert got == RopeScalingType(expected)


def test_rope_table_is_the_old_mapping() -> None:
    assert formats.table("optimizations")["ROPE_SCALING"] == DECLARED_EXPECTED_TABLE


def test_warmup_table_is_the_old_prompts() -> None:
    assert formats.table("optimizations")["WARMUP_FAMILIES"] == WARMUP_EXPECTED


@pytest.mark.parametrize(
    ("model_type", "expected_family"),
    [
        ("qwen", "qwen"),
        ("llama", "llama"),
        ("deepseek", "deepseek"),
        ("gemma", "gemma"),
        ("generic", "generic"),
        ("unknown-family", "generic"),
    ],
)
def test_warmup_selects_the_same_prompts_as_before(
    monkeypatch: pytest.MonkeyPatch, model_type: str, expected_family: str
) -> None:
    mgr = ModelWarmupManager()
    captured: list[list[str]] = []
    monkeypatch.setattr(
        mgr, "warmup_kv_cache", lambda model, prompts: captured.append(list(prompts))
    )
    mgr.warmup(object(), model_type, compile=False)
    assert captured == [WARMUP_EXPECTED[expected_family]]


DECLARED_EXPECTED_TABLE = {
    "linear": "linear",
    "dynamic": "dynamic_ntk",
    "dynamic_ntk": "dynamic_ntk",
    "ntk": "dynamic_ntk",
    "yarn": "yarn",
    "longrope": "longrope",
    "llama3": "llama3",
    "su": "llama3",
    "longrope_scaling": "longrope",
}
