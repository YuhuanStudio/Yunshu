"""YUNSHU_YARN_FACTOR: the config declaration, the refusals, and the frequencies upstream builds from it."""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest

from yunshu_engine.arch import manifest
from yunshu_engine.arch.qwen35 import hooks as q35_hooks
from yunshu_engine.arch.qwen35 import yarn


def _config(
    rope: dict | None = None, model_type: str = "qwen3_5", native: int = 262144
) -> dict:
    return {
        "model_type": model_type,
        "text_config": {
            "max_position_embeddings": native,
            "rope_parameters": rope
            or {
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "type": "default",
            },
        },
    }


def test_factor_one_touches_nothing():
    config = _config()
    before = copy.deepcopy(config)
    assert yarn.extend_config(config, 1.0) is None
    assert config == before


def test_declaration_is_the_model_card_form():
    config = _config()
    info = yarn.extend_config(config, 4.0)
    text = config["text_config"]
    assert info == {"factor": 4.0, "native": 262144, "limit": 1048576}
    assert text["max_position_embeddings"] == 1048576
    params = text["rope_parameters"]
    assert params["type"] == params["rope_type"] == "yarn"
    assert (
        params["factor"] == 4.0 and params["original_max_position_embeddings"] == 262144
    )
    # every other key the family needs survives
    assert params["mrope_section"] == [11, 11, 10] and params["rope_theta"] == 10000000


@pytest.mark.parametrize("factor", [0.5, float("nan"), float("inf")])
def test_bad_factor_refused(factor):
    with pytest.raises(ValueError, match="finite and >= 1"):
        yarn.extend_config(_config(), factor)


def test_other_families_refused_by_name():
    with pytest.raises(ValueError, match="gemma4"):
        yarn.extend_config(_config(model_type="gemma4"), 4.0)


@pytest.mark.parametrize("declared", ["yarn", "linear", "longrope"])
def test_checkpoint_that_scales_already_is_refused(declared):
    rope = {
        "mrope_section": [11, 11, 10],
        "rope_theta": 1e7,
        "partial_rotary_factor": 0.25,
        "type": declared,
    }
    with pytest.raises(ValueError, match="already declares rope scaling"):
        yarn.extend_config(_config(rope=rope), 4.0)


def test_base_hooks_refuse_a_family_without_extension(monkeypatch):
    hooks = manifest.LoadHooks()
    assert hooks.extend_context({}, 1.0) is None
    with pytest.raises(ValueError, match="no context extension"):
        hooks.extend_context({}, 4.0)


def test_qwen35_hooks_remember_the_declaration_and_check_the_model():
    hooks = q35_hooks.Qwen35Hooks()
    config = _config()
    assert hooks.yarn is None
    hooks.extend_context(config, 4.0)
    assert hooks.yarn["limit"] == 1048576
    scaled = 1 + 0.1 * math.log(4.0)
    good = SimpleNamespace(
        named_modules=lambda: [
            (
                "a",
                SimpleNamespace(
                    rotary_emb=SimpleNamespace(
                        fused_apply=False, attention_scaling=scaled
                    )
                ),
            )
        ]
    )
    hooks.after_load(good)
    native = SimpleNamespace(
        named_modules=lambda: [
            (
                "a",
                SimpleNamespace(
                    rotary_emb=SimpleNamespace(fused_apply=True, attention_scaling=1.0)
                ),
            )
        ]
    )
    with pytest.raises(RuntimeError, match="did not take the YaRN declaration"):
        hooks.after_load(native)
    with pytest.raises(RuntimeError, match="no MRoPE module"):
        hooks.after_load(SimpleNamespace(named_modules=lambda: []))


def test_native_hooks_skip_the_check():
    q35_hooks.Qwen35Hooks().after_load(
        SimpleNamespace(named_modules=lambda: pytest.fail("walked"))
    )


def test_fingerprint_follows_the_setting(monkeypatch):
    from yunshu_engine import settings

    hooks = q35_hooks.Qwen35Hooks()
    assert hooks.fingerprint_extra() == {}
    monkeypatch.setenv("YUNSHU_YARN_FACTOR", "4")
    assert settings.get("YUNSHU_YARN_FACTOR") == 4.0
    assert hooks.fingerprint_extra() == {"yarn_factor": 4.0}


def _hf_yarn(dim, base, factor, original, beta_fast=32, beta_slow=1):
    """transformers' _compute_yarn_parameters (truncate=True), in numpy."""

    def corr(n):
        return dim * math.log(original / (n * 2 * math.pi)) / (2 * math.log(base))

    low, high = (
        max(math.floor(corr(beta_fast)), 0),
        min(math.ceil(corr(beta_slow)), dim - 1),
    )
    if low == high:
        high += 0.001
    ramp = np.clip((np.arange(dim // 2, dtype=np.float32) - low) / (high - low), 0, 1)
    pos = base ** (np.arange(0, dim, 2, dtype=np.float32) / dim)
    extra = 1.0 - ramp
    return (1.0 / (factor * pos)) * (1 - extra) + (1.0 / pos) * extra, 0.1 * math.log(
        factor
    ) + 1.0


def test_upstream_rotary_builds_the_declared_yarn():
    """The declaration this module writes is the one mlx-vlm turns into HF's YaRN frequencies (independent numpy
    reference), with the attention factor and the fused kernel off."""
    pytest.importorskip("mlx.core")
    from mlx_vlm.models.qwen3_5.language import Qwen3_5RotaryEmbedding

    config = _config()
    yarn.extend_config(config, 4.0)
    text = config["text_config"]
    params = dict(text["rope_parameters"])
    params["type"] = "yarn"
    rope = Qwen3_5RotaryEmbedding(
        64,
        max_position_embeddings=text["max_position_embeddings"],
        base=params["rope_theta"],
        mrope_section=params["mrope_section"],
        rope_parameters=params,
    )
    freq, scaling = _hf_yarn(64, 10000000, 4.0, 262144)
    np.testing.assert_allclose(np.array(rope.inv_freq), freq, rtol=1e-5)
    assert abs(rope.attention_scaling - scaling) < 1e-6
    assert rope.fused_apply is False
    # and it differs from the native table where the ramp bites
    native = Qwen3_5RotaryEmbedding(
        64, max_position_embeddings=262144, base=10000000, mrope_section=[11, 11, 10]
    )
    assert not np.allclose(np.array(native.inv_freq), np.array(rope.inv_freq))
