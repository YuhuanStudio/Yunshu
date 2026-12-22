"""``rope_scaling`` reaches the rotary embedding of the five text families whose mlx-vlm class builds a plain
``nn.RoPE`` (mlx-lm c99e51b is not what serves them). Tiny configs, no weights."""

from __future__ import annotations

import importlib
import inspect

import mlx.nn as nn
import pytest

from yunshu_engine.rope_scaling import SCALED_ROPE_FAMILIES, apply_rope_scaling

TINY = {
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "vocab_size": 128,
    "head_dim": 16,
    "rms_norm_eps": 1e-5,
    "layer_norm_eps": 1e-5,
    "layer_norm_epsilon": 1e-5,
    "norm_epsilon": 1e-5,
    "rope_theta": 10000.0,
    "use_qkv_bias": False,
    "partial_rotary_factor": 0.25,
}
LINEAR4 = {"type": "linear", "factor": 4.0}


def _build(model_type: str):
    module = importlib.import_module(f"mlx_vlm.models.{model_type}.language")
    config_module = importlib.import_module(f"mlx_vlm.models.{model_type}.config")
    cfg = config_module.ModelConfig.from_dict({"model_type": model_type, **TINY})
    return module.LanguageModel(cfg)


def _ropes(model) -> list[nn.RoPE]:
    return [
        m.rope
        for _n, m in model.named_modules()
        if isinstance(getattr(m, "rope", None), nn.RoPE)
    ]


@pytest.mark.parametrize("model_type", sorted(SCALED_ROPE_FAMILIES))
def test_linear_rope_scaling_reaches_every_attention_rope(model_type):
    model = _build(model_type)
    before = _ropes(model)
    assert len(before) == 2
    if any(r.scale != 1.0 for r in before):
        pytest.skip("mlx-vlm applies rope_scaling itself now: drop this patch")
    replaced = apply_rope_scaling(
        model, {"model_type": model_type, "rope_scaling": LINEAR4}
    )
    assert replaced == 2
    after = _ropes(model)
    assert [r.scale for r in after] == [0.25, 0.25]
    # the geometry the checkpoint already had is kept
    assert [(r.dims, r.base, r.traditional) for r in after] == [
        (r.dims, r.base, r.traditional) for r in before
    ]


@pytest.mark.parametrize("model_type", sorted(SCALED_ROPE_FAMILIES))
def test_no_scaling_or_default_type_leaves_the_rope_alone(model_type):
    model = _build(model_type)
    ropes = _ropes(model)
    assert apply_rope_scaling(model, {"model_type": model_type}) == 0
    assert (
        apply_rope_scaling(
            model, {"model_type": model_type, "rope_scaling": {"type": "default"}}
        )
        == 0
    )
    assert _ropes(model) == ropes


def test_scaling_in_the_text_config_and_other_families_are_handled():
    model = _build("phi")
    cfg = {"model_type": "phi", "text_config": {"rope_scaling": LINEAR4}}
    assert apply_rope_scaling(model, cfg) == 2
    # mixtral already honours rope_scaling in mlx-vlm and is not in the table
    assert "mixtral" not in SCALED_ROPE_FAMILIES
    assert (
        apply_rope_scaling(model, {"model_type": "mixtral", "rope_scaling": LINEAR4})
        == 0
    )


def test_the_loader_applies_it_after_the_model_is_built():
    from yunshu_engine import engine_load

    src = inspect.getsource(engine_load)
    assert src.index("apply_rope_scaling(model, config)") > src.index(
        "model = model_class.Model(model_config)"
    )
