"""The MTP head's norm-convention guard (SPEC-47 L143, mlx-serve 1f27578b parity).

Qwen's original (HF-layout) checkpoints and some quantized exports ship a dense
MTP head's RMSNorm scales delta-encoded (stored as ``gamma - 1``); the drafter's
norms multiply by ``w``, so an unfolded head drafts garbage at ~0% acceptance
with no error at all. mlx-serve's probe read 3 of the 7 norms a dense head owns
and missed a tight-gamma head whose wide pre_fc norms ran 97-99% negative
(Qwen3.5-2B-3bit-mtp: acceptance 0.00 -> 0.52 once every norm is probed). The
guard probes every norm the head owns, takes the max negative fraction against
the 5% bar, and folds +1.0 through a float32 intermediate back to the original
dtype. A folded head (positive by construction — the served
Jundot/Qwen3.8-27B-oQ4e-mtp head measures 0.0% negatives on all seven) is left
bit-identical.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from safetensors.numpy import save_file

from yunshu_engine.arch.qwen35.mlxvlm_mtp import (
    _fold_delta_norms,
    _load_drafter_in_memory,
)

NORM_KEYS = (
    "pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden.weight",
    "layers.0.input_layernorm.weight",
    "layers.0.post_attention_layernorm.weight",
    "layers.0.self_attn.q_norm.weight",
    "layers.0.self_attn.k_norm.weight",
    "norm.weight",
)
# The three keys mlx-serve's old probe read — all clean on the trap head below.
OLD_PROBE_KEYS = (
    "layers.0.input_layernorm.weight",
    "layers.0.self_attn.q_norm.weight",
    "norm.weight",
)

TEXT_CFG = {
    "model_type": "qwen3_5",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": 128,
    "mtp_num_hidden_layers": 1,
    "tie_word_embeddings": True,
    "rope_theta": 1000000.0,
    "rms_norm_eps": 1e-6,
    "num_experts": 0,
    "layer_types": ["full_attention"],
    "linear_num_value_heads": 2,
    "linear_num_key_heads": 2,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 4,
    "max_position_embeddings": 4096,
}


@pytest.fixture(autouse=True)
def _cpu_device():
    """Everything here is load-time arithmetic on tiny tensors: keep it off the GPU."""
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def _tight(mean: float, negs: int, n: int = 64) -> mx.array:
    """mlx-serve's test pattern: `negs` channels sit 0.02 below `mean`, the rest
    0.001 above — a norm whose negative fraction is `negs / n`."""
    return mx.array([mean - 0.02 if i < negs else mean + 0.001 for i in range(n)])


def _delta_head() -> dict:
    """The trap head: tight layer norms under the 5% bar, the wide pre_fc pair
    carrying the delta signature (mlx-serve's Qwen3.5-2B shape)."""
    return {
        "pre_fc_norm_embedding.weight": _tight(-0.43, 63),
        "pre_fc_norm_hidden.weight": _tight(-0.28, 62),
        "layers.0.input_layernorm.weight": _tight(0.33, 0),
        "layers.0.post_attention_layernorm.weight": _tight(0.41, 0),
        "layers.0.self_attn.q_norm.weight": _tight(0.81, 1),
        "layers.0.self_attn.k_norm.weight": _tight(0.77, 1),
        "norm.weight": _tight(2.81, 0),
        "fc.weight": mx.array([[0.5, -0.5], [-0.25, 0.25]]),
    }


def _folded_head() -> dict:
    """The served pack's convention: every norm positive by construction
    (Jundot/Qwen3.8-27B-oQ4e-mtp measured 0.0% negatives, means +0.54..+2.25)."""
    return {
        "pre_fc_norm_embedding.weight": mx.array([0.5393] * 64),
        "pre_fc_norm_hidden.weight": mx.array([0.8428] * 64),
        "layers.0.input_layernorm.weight": mx.array([1.0360] * 64),
        "layers.0.post_attention_layernorm.weight": mx.array([1.2063] * 64),
        "layers.0.self_attn.q_norm.weight": mx.array([1.7908] * 64),
        "layers.0.self_attn.k_norm.weight": mx.array([1.7794] * 64),
        "norm.weight": mx.array([2.2520] * 64),
        "fc.weight": mx.array([[0.5, -0.5], [-0.25, 0.25]]),
    }


def _neg_fraction(value: mx.array) -> float:
    return float((value < 0).astype(mx.float32).mean().item())


class TestFoldDeltaNorms:
    def test_the_tight_gamma_head_folds_on_its_wide_pre_fc_norms(self, caplog):
        weights = _delta_head()
        originals = dict(weights)
        with caplog.at_level(
            logging.WARNING, logger="yunshu_engine.arch.qwen35.mlxvlm_mtp"
        ):
            folded = _fold_delta_norms(weights)
        assert folded is True
        assert "delta-encoded" in caplog.text
        for key in NORM_KEYS:
            assert bool(mx.array_equal(weights[key], originals[key] + 1.0).item()), key
            assert bool((weights[key] > 0).all().item()), key
        # A non-norm tensor is never touched.
        assert bool(mx.array_equal(weights["fc.weight"], originals["fc.weight"]).item())

    def test_a_folded_head_is_left_bit_identical(self):
        weights = _folded_head()
        originals = dict(weights)
        assert _fold_delta_norms(weights) is False
        for key, value in originals.items():
            assert bool(mx.array_equal(weights[key], value).item()), key
            assert weights[key].dtype == value.dtype

    def test_the_three_norm_probe_would_have_missed_it(self):
        # The regression class: every key the old 3-norm probe read sits under
        # the bar, so a subset probe answers "folded" on a delta-encoded head.
        weights = _delta_head()
        for key in OLD_PROBE_KEYS:
            assert _neg_fraction(weights[key]) <= 0.05, key
        assert _fold_delta_norms(weights) is True

    def test_a_partial_head_folds_only_what_it_owns(self):
        weights = {
            "pre_fc_norm_embedding.weight": _tight(-0.43, 63),
            "norm.weight": _tight(2.81, 0),
            "fc.weight": mx.array([[0.5, -0.5]]),
        }
        originals = dict(weights)
        assert _fold_delta_norms(weights) is True
        assert set(weights) == set(originals)  # nothing invented
        assert bool(
            mx.array_equal(
                weights["norm.weight"], originals["norm.weight"] + 1.0
            ).item()
        )
        assert bool(mx.array_equal(weights["fc.weight"], originals["fc.weight"]).item())

    def test_non_floating_and_multidimensional_values_are_skipped(self):
        weights = {
            "norm.weight": mx.array([1, 2, 3]),  # integer: not a scale to fold
            "layers.0.self_attn.q_norm.weight": mx.array([[0.5], [-0.5]]),  # 2-D
            "layers.0.input_layernorm.weight": mx.array([1.1] * 64),  # clean float
        }
        originals = {key: value for key, value in weights.items()}
        assert _fold_delta_norms(weights) is False
        for key, value in originals.items():
            assert bool(mx.array_equal(weights[key], value).item()), key

    def test_the_fold_keeps_the_original_dtype(self):
        delta = _tight(-0.43, 63).astype(mx.bfloat16)
        clean = mx.array([2.811] * 64).astype(mx.bfloat16)
        weights = {"pre_fc_norm_embedding.weight": delta, "norm.weight": clean}
        assert _fold_delta_norms(weights) is True
        for key in ("pre_fc_norm_embedding.weight", "norm.weight"):
            assert weights[key].dtype == mx.bfloat16, key
        # float32 intermediate, then back: exact against the same computation.
        expected = (delta.astype(mx.float32) + 1.0).astype(mx.bfloat16)
        assert bool(
            mx.array_equal(weights["pre_fc_norm_embedding.weight"], expected).item()
        )


def _reference_param_shapes() -> dict:
    """The upstream drafter's own parameter tree (name -> shape), built on CPU."""
    from mlx_vlm.speculative.drafters.qwen3_5_mtp.config import Qwen3_5MTPConfig
    from mlx_vlm.speculative.drafters.qwen3_5_mtp.qwen3_5_mtp import (
        Qwen3_5MTPDraftModel,
    )

    config = Qwen3_5MTPConfig.from_dict(
        {
            "model_type": "qwen3_5_mtp",
            "text_config": TEXT_CFG,
            "block_size": int(TEXT_CFG["mtp_num_hidden_layers"]) + 2,
            "tie_word_embeddings": True,
        }
    )
    flat: dict = {}

    def walk(obj, prefix: str = "") -> None:
        if isinstance(obj, dict):
            for key, value in obj.items():
                walk(value, f"{prefix}{key}.")
        elif isinstance(obj, list):
            for index, value in enumerate(obj):
                walk(value, f"{prefix}{index}.")
        elif isinstance(obj, mx.array):
            flat[prefix[:-1]] = obj

    walk(Qwen3_5MTPDraftModel(config).parameters())
    return {name: tuple(array.shape) for name, array in flat.items()}


def _write_pack(directory: Path, *, delta: bool) -> dict:
    """A one-shard Qwen3.5-family pack (native ``language_model.mtp.*`` form)
    whose seven head norms are delta-encoded (``delta``) or folded positives."""
    shapes = _reference_param_shapes()
    rng = np.random.default_rng(7)
    # The shard stores tensors under the FULL index keys (the native
    # ``language_model.mtp.*`` form, as the served packs do); the loader strips
    # the prefix when it maps them onto the drafter's parameter names.
    tensors: dict = {}
    by_name: dict = {}
    for name, shape in shapes.items():
        if name in NORM_KEYS:
            if delta:
                if name.startswith("pre_fc"):
                    values = -rng.uniform(
                        0.1, 0.9, size=shape
                    )  # the wide pair: all negative
                else:
                    values = rng.uniform(0.3, 2.8, size=shape)  # tight: 0% negative
            else:
                values = rng.uniform(0.3, 2.8, size=shape) + 0.1  # folded: all positive
        else:
            values = rng.normal(0.0, 0.1, size=shape)
        values = values.astype(np.float32)
        by_name[name] = values
        tensors[f"language_model.mtp.{name}"] = values
    save_file(tensors, str(directory / "model.safetensors"))
    weight_map = {key: "model.safetensors" for key in tensors}
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )
    (directory / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "text_config": TEXT_CFG})
    )
    return by_name


class TestLoaderWiring:
    def test_a_delta_head_pack_loads_folded_through_the_drafter_loader(self, tmp_path):
        tensors = _write_pack(tmp_path, delta=True)
        loaded = _load_drafter_in_memory(str(tmp_path))
        flat = _flatten(loaded.parameters())
        for name in NORM_KEYS:
            expected = mx.array(tensors[name] + np.float32(1.0))
            assert bool(mx.array_equal(flat[name], expected).item()), name

    def test_a_folded_head_pack_loads_unchanged_through_the_drafter_loader(
        self, tmp_path
    ):
        tensors = _write_pack(tmp_path, delta=False)
        loaded = _load_drafter_in_memory(str(tmp_path))
        flat = _flatten(loaded.parameters())
        for name in NORM_KEYS:
            expected = mx.array(tensors[name])
            assert bool(mx.array_equal(flat[name], expected).item()), name


def _flatten(obj, prefix: str = "") -> dict:
    flat: dict = {}

    def walk(value, path: str) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                walk(item, f"{path}{key}.")
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, f"{path}{index}.")
        elif isinstance(value, mx.array):
            flat[path[:-1]] = value

    walk(obj, prefix)
    return flat
