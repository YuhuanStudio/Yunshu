"""The tied-head probe (quantized embedding read as a linear) is built by one helper for both heads."""

import mlx.core as mx
import mlx.nn as nn

from yunshu_engine.blocks import linear as lin_mod


def _emb():
    e = nn.QuantizedEmbedding(64, 64, group_size=64, bits=4)
    return e


def test_embedding_as_linear_shares_the_table():
    e = _emb()
    lin = lin_mod.embedding_as_linear(e)
    assert isinstance(lin, nn.QuantizedLinear)
    assert lin.weight is e.weight and lin.scales is e.scales and lin.biases is e.biases
    assert (lin.bits, lin.group_size, lin.mode) == (4, 64, "affine")


def test_head_linear_uses_the_helper_and_matches_as_linear():
    e = _emb()

    class Body:
        embed_tokens = e

    class Top:
        lm_head = None

    lin = lin_mod.head_linear(Body(), Top())
    x = mx.random.normal((3, 64)).astype(mx.bfloat16)
    assert mx.array_equal(lin(x), e.as_linear(x))


def test_head_linear_prefers_lm_head_and_none_for_float():
    class Body:
        embed_tokens = nn.Embedding(8, 8)

    class Top:
        lm_head = None

    assert lin_mod.head_linear(Body(), Top()) is None
    sentinel = object()
    Top.lm_head = sentinel
    assert lin_mod.head_linear(Body(), Top()) is sentinel
