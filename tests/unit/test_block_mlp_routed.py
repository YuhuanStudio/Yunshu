"""routed_moe block: registered, protocol-conforming, row-invariant, equal to the module's own forward."""

import mlx.core as mx
import pytest

from yunshu_engine.blocks import registry


@pytest.fixture(autouse=True)
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def tiny_glm():
    from mlx_lm.models import glm4_moe

    mx.random.seed(0)
    a = glm4_moe.ModelArgs(
        model_type="glm4_moe", vocab_size=64, hidden_size=32, intermediate_size=64,
        max_position_embeddings=128, moe_intermediate_size=16, norm_topk_prob=True,
        num_attention_heads=2, n_group=2, head_dim=16, topk_group=1, n_shared_experts=1,
        n_routed_experts=8, routed_scaling_factor=1.5, num_experts_per_tok=2,
        first_k_dense_replace=0, num_hidden_layers=1, num_key_value_heads=1,
        rms_norm_eps=1e-5, rope_theta=10000.0, rope_scaling=None, use_qk_norm=False,
        tie_word_embeddings=False, attention_bias=False, partial_rotary_factor=0.5,
    )  # fmt: skip
    m = glm4_moe.MoE(a)
    m.gate.weight = mx.random.normal(m.gate.weight.shape)
    m.gate.e_score_correction_bias = mx.random.normal((8,)) * 0.1
    return m, a


def tiny_qwen():
    from mlx_lm.models import qwen3_moe

    mx.random.seed(1)
    a = qwen3_moe.ModelArgs(
        model_type="qwen3_moe", hidden_size=32, num_hidden_layers=1, intermediate_size=64,
        num_attention_heads=2, num_experts=8, num_experts_per_tok=2, decoder_sparse_step=1,
        mlp_only_layers=[], moe_intermediate_size=16, rms_norm_eps=1e-5, vocab_size=64,
        num_key_value_heads=1, head_dim=16, rope_theta=10000.0, tie_word_embeddings=False,
        max_position_embeddings=128, norm_topk_prob=True,
    )  # fmt: skip
    return qwen3_moe.Qwen3MoeSparseMoeBlock(a), a


def test_registered_and_conforming():
    cls = registry.get("mlp", "routed_moe")
    assert cls is not None and cls.kind == "routed_moe"
    assert cls.invariance.split_invariant is False


@pytest.mark.parametrize("make", [tiny_glm, tiny_qwen])
def test_rows_bit_equal_module_forward(make):
    module, cfg = make()
    block = registry.bind("mlp", "routed_moe", module, cfg, 0)
    x = mx.random.normal((3, 32))
    mx.eval(x)
    out3 = block(x, [(0, 1), (1, 2), (2, 3)], None)
    for i in range(3):
        own = module(x[i : i + 1][None])[0]
        one = block(x[i : i + 1], [(0, 1)], None)
        assert mx.array_equal(one, own).item()
        assert mx.array_equal(out3[i : i + 1], own).item()
    y = mx.random.normal((6, 32))
    out = block(y, [(0, 2), (2, 4), (4, 6)], None)
    for s in (0, 2, 4):
        assert mx.array_equal(out[s : s + 2], module(y[s : s + 2][None])[0]).item()


def test_kvplan_like_spans_and_none():
    module, cfg = tiny_qwen()
    block = registry.bind("mlp", "routed_moe", module, cfg, 0)
    x = mx.random.normal((4, 32))

    class Plan:
        T = 2

    a = block(x, Plan(), None)
    b = block(x, [(0, 2), (2, 4)], None)
    assert mx.array_equal(a, b).item()
    assert mx.array_equal(block(x, None, None), module(x[None])[0]).item()


def test_bind_rejects_non_moe():
    cls = registry.get("mlp", "routed_moe")
    assert cls is not None
    with pytest.raises(TypeError):
        cls.bind(object(), None)
