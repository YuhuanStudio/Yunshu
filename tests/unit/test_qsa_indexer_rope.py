"""The QSA indexer rotates its queries and pooled block keys with the SAME rotary object as the attention, so a YaRN
``rope_parameters`` scales both (splash 40470bbd: the indexer's rope scale must follow the attention's)."""

import mlx.core as mx
import numpy as np
import pytest

from yunshu_engine.arch.qwen4.family import qwen4_first_module

language = qwen4_first_module("language")
config = qwen4_first_module("config")
pytestmark = pytest.mark.skipif(
    language is None or config is None, reason="mlx-vlm has no Qwen4 module"
)

YARN = {
    "type": "yarn",
    "factor": 8.0,
    "original_max_position_embeddings": 4096,
    "mrope_section": [11, 11, 10],
    "rope_theta": 10_000_000,
    "partial_rotary_factor": 0.25,
    "mrope_interleaved": True,
}
DEFAULT = {
    "type": "default",
    "mrope_section": [11, 11, 10],
    "rope_theta": 10_000_000,
    "partial_rotary_factor": 0.25,
    "mrope_interleaved": True,
}


def attention(rope_parameters):
    cfg = config.TextConfig(
        model_type="qwen4_exp_text",
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=64,
        moe_intermediate_size=64,
        rms_norm_eps=1e-6,
        vocab_size=100,
        num_key_value_heads=2,
        max_position_embeddings=65536,
        head_dim=128,
        indexer_head_dim=128,
        rope_parameters=dict(rope_parameters),
    )
    return language.Qwen4ExpAttention(cfg)


def rotate(at, positions):
    rng = np.random.default_rng(0)
    x = mx.array(
        rng.normal(size=(1, 4, len(positions), 128)).astype(np.float32)
    ).astype(mx.bfloat16)
    pos = mx.array(np.tile(np.array(positions, dtype=np.int32)[None, None], (3, 1, 1)))
    via_indexer = at.indexer._apply_rope(x, pos)
    via_attention = at.rotary_emb.apply_rotary(x, x, pos, unsqueeze_dim=1)[0]
    mx.eval(via_indexer, via_attention)
    return np.array(via_indexer.astype(mx.float32)), np.array(
        via_attention.astype(mx.float32)
    )


@pytest.mark.parametrize("rope", [DEFAULT, YARN], ids=["default", "yarn"])
def test_indexer_uses_the_attention_rotary_object(rope):
    at = attention(rope)
    assert at.indexer.rotary_emb is at.rotary_emb


@pytest.mark.parametrize("rope", [DEFAULT, YARN], ids=["default", "yarn"])
def test_indexer_rope_equals_attention_rope(rope):
    indexer, attn = rotate(attention(rope), [3, 4000, 70000, 262143])
    assert np.array_equal(indexer, attn)


def test_yarn_changes_the_indexer_rotation():
    """Not vacuous: under YaRN the indexer's rotation really differs from the default rope's at long positions."""
    positions = [5000, 70000]
    yarn_out, _ = rotate(attention(YARN), positions)
    default_out, _ = rotate(attention(DEFAULT), positions)
    assert not np.allclose(yarn_out, default_out, atol=1e-3)
