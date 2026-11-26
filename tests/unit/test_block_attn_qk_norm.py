"""qk_norm_gqa block: bit-identical to Qwen3's own attention forward on a tiny model (CPU float32)."""

from __future__ import annotations

import pytest

from tests.support.block_attn_plain_support import cpu_device  # noqa: F401,F811

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from mlx_lm.models import qwen3  # noqa: E402

from tests.support.block_attn_plain_support import inputs, own_decode, run_block  # noqa: E402
from yunshu_engine.blocks import registry  # noqa: E402
from yunshu_engine.blocks.protocol import KVSpec  # noqa: E402

QWEN3 = dict(
    model_type="qwen3",
    hidden_size=64,
    num_hidden_layers=1,
    intermediate_size=128,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=32,
    rms_norm_eps=1e-6,
    vocab_size=64,
    max_position_embeddings=512,
    rope_theta=1e6,
    tie_word_embeddings=True,
)


def tiny_qwen3_attn(seed: int = 0):
    mx.random.seed(seed)
    attn = qwen3.Model(qwen3.ModelArgs.from_dict(QWEN3)).model.layers[0].self_attn
    # non-trivial norm weights: a block that skips or mixes up q_norm / k_norm cannot pass on ones
    attn.q_norm.weight = 1.0 + 0.5 * mx.random.normal(attn.q_norm.weight.shape)
    attn.k_norm.weight = 1.0 + 0.5 * mx.random.normal(attn.k_norm.weight.shape)
    mx.eval(attn.parameters())
    return attn


def test_registered_with_the_protocol_surface():
    cls = registry.get("attention", "qk_norm_gqa")
    assert cls is not None and cls.kind == "qk_norm_gqa"
    block = registry.bind("attention", "qk_norm_gqa", tiny_qwen3_attn(), None, 0)
    assert block.kv_spec() == KVSpec("slot_ragged", 1, 32)


def test_one_row_and_a_batch_are_bit_identical_to_the_modules_own_forward():
    attn = tiny_qwen3_attn()
    block = registry.bind("attention", "qk_norm_gqa", attn, None, 0)
    prefixes, tokens = inputs()
    out, slots, ids = run_block(block, attn, prefixes, tokens)
    for r, (p, t) in enumerate(zip(prefixes, tokens, strict=True)):
        want, keys, _, _ = own_decode(attn, p, t)
        assert mx.array_equal(out[r], want[0])
        n = p.shape[1]
        # the key written to the slot is the normed + roped key the module's own cache holds
        assert mx.array_equal(
            slots.k[0][ids[r], :, n : n + 1, :], keys[0, :, n : n + 1, :]
        )
        solo, _, _ = run_block(block, attn, [p], [t])
        assert mx.array_equal(solo[0], out[r])


def test_the_norms_matter():
    attn = tiny_qwen3_attn()
    block = registry.bind("attention", "qk_norm_gqa", attn, None, 0)
    prefixes, tokens = inputs(1)
    out, _, _ = run_block(block, attn, prefixes, tokens)
    attn.k_norm.weight = attn.k_norm.weight * 2.0
    changed, _, _ = run_block(block, attn, prefixes, tokens)
    assert not mx.array_equal(out, changed)


def test_a_module_without_norms_is_refused():
    from tests.support.block_attn_plain_support import tiny_attn  # noqa: E402

    with pytest.raises(ValueError, match="q_norm"):
        registry.bind("attention", "qk_norm_gqa", tiny_attn(), None, 0)
