"""The tied-head probe (quantized embedding read as a linear) is built by one helper for both heads; the lane head is row-invariant."""

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from yunshu_engine.blocks import linear as lin_mod
from yunshu_engine.kernels.tensorfold.lane_qmm import ready


def _emb(vocab=256, dim=128):
    e = nn.QuantizedEmbedding(vocab, dim, group_size=64, bits=4)
    # the lane kernel reads bf16 scales (every served checkpoint)
    e.set_dtype(mx.bfloat16)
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
    x = mx.random.normal((3, 128)).astype(mx.bfloat16)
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


@pytest.mark.skipif(not ready(), reason="lane kernel not ready on this GPU")
def test_lane_head_rows_are_invariant_to_batch_size_and_position():
    """The measured fact behind the census reason: the lane head is row-invariant (rows 1..48, any position) but a second copy."""
    mx.random.seed(3)
    head = lin_mod.lane_head(_emb())
    assert isinstance(head, lin_mod.LaneLinear)
    x = mx.random.normal((48, 128)).astype(mx.bfloat16)
    full = head(x)
    for m in (1, 2, 3, 4, 5, 6, 7, 8, 16, 17, 33, 48):
        assert mx.array_equal(head(x[:m]), full[:m]).item(), m
    for i in (0, 5, 31, 47):
        assert mx.array_equal(head(x[i : i + 1]), full[i : i + 1]).item(), i
