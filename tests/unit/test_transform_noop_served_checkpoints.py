"""The weight transform the engine's VLM load now runs (``_transform_quantized_weights``) is a no-op for the checkpoints we serve:
their ``quantization_config`` is an MLX quantization dict (no ``quant_method``), or absent, so neither the ModelOpt nor the
compressed-tensors branch applies. Reads config.json only (no weights, no GPU); a checkpoint directory that is absent is skipped."""

from pathlib import Path

import pytest

from yunshu_verify import paths as _vpaths

pytest.importorskip("mlx_vlm")

PRIMARY, SECONDARY = (
    Path(f"{_vpaths.MODELS_PRIMARY}"),
    Path(f"{_vpaths.MODELS_SECONDARY}"),
)
CHECKPOINTS = (
    PRIMARY / "Jundot/Qwen3.8-27B-oQ4e-mtp",
    SECONDARY / "Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp",
    PRIMARY / "gemma-4-e4b-it-bf16",
    PRIMARY / "Qwen3-Omni-30B-A3B-Instruct-4bit",
    PRIMARY / "Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit",
    PRIMARY / "Jundot/GLM-5.3-Flash-oQ2e-mtp",
    PRIMARY / "DeepSeek-V4-Flash-0731-oQ2e-mtp",
    PRIMARY / "Qwen3.5-9B-MLX-4bit",
)


def test_the_transform_returns_the_same_weights_and_no_quantization():
    """Every checkpoint directory present on this machine (the helper Mac has none: nothing to check there, no skip)."""
    import json

    from yunshu_engine.engine_load import _transform_quantized_weights

    for path in CHECKPOINTS:
        if not (path / "config.json").exists():
            continue
        config = json.loads((path / "config.json").read_text())
        before = json.dumps(config, sort_keys=True)
        # identity is what is checked: the transform must not touch arrays
        weights = {"a.weight": object(), "a.scales": object()}
        out = _transform_quantized_weights(weights, config)
        assert out is weights and list(out) == ["a.weight", "a.scales"], path.name
        assert json.dumps(config, sort_keys=True) == before, path.name


def test_the_inkling_config_is_not_transformed_either(tmp_path):
    from yunshu_engine.engine_load import _transform_quantized_weights

    config = {
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    }
    weights = {"model.llm.layers.0.mlp.experts.w13_weight": object()}
    out = _transform_quantized_weights(weights, config)
    # the ModelOpt branch keys on weight_scale / weight_scale_2 names; Inkling's native names do not match, so it passes through
    assert out is weights and "quantization" not in config
