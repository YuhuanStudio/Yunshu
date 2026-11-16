"""Flash-Next head calls on a 5/8-bit head take at most HEAD_ROWS rows: the exact verify qmv kernel
spills its per-row accumulators past 8 rows, and its per-row arithmetic does not depend on the row count,
so the sliced logits are the same bits."""

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from yunshu_engine.round_driver import flashnext as fn


class _FakeLM:
    def __init__(self, head, tied=False):
        self.args = SimpleNamespace(tie_word_embeddings=tied)
        self.lm_head = head
        self.calls: list[int] = []

    def speculative_logits_from_hidden(self, x):
        self.calls.append(int(x.shape[1]))
        return x * 2.0


def _quantized(bits):
    q = nn.QuantizedLinear(64, 32, bias=False, group_size=64, bits=bits)
    return q


@pytest.mark.parametrize("bits", [5, 8])
def test_spilling_head_is_sliced(bits):
    lm = _FakeLM(_quantized(bits))
    x = mx.arange(37 * 3, dtype=mx.float32).reshape(37, 3)
    out = fn.head_logits(lm, x)
    assert lm.calls == [8, 8, 8, 8, 5]
    assert np.array_equal(np.array(out), np.array(x * 2.0))


@pytest.mark.parametrize(
    "head,tied",
    [(_quantized(4), False), (nn.Linear(64, 32), False), (_quantized(8), True)],
)
def test_other_heads_take_one_call(head, tied):
    lm = _FakeLM(head, tied)
    fn.head_logits(lm, mx.zeros((37, 3)))
    assert lm.calls == [37]


def test_short_calls_unchanged():
    lm = _FakeLM(_quantized(8))
    fn.head_logits(lm, mx.zeros((fn.HEAD_ROWS, 3)))
    assert lm.calls == [fn.HEAD_ROWS]


def test_verify_qmv_kernel_rows_are_slice_invariant():
    """The real kernel (mlx-vlm's exact affine verify head) on an 8-bit head: 40 rows in one call equal
    the same rows in 8-row slices and one at a time, bit for bit."""
    from mlx_vlm.models.quantized_verifier import optimized_affine_linear

    if not mx.metal.is_available():
        pytest.skip("needs Metal")
    mx.random.seed(0)
    dense = nn.Linear(512, 1024, bias=False)
    dense.weight = (mx.random.normal((1024, 512)) * 0.05).astype(mx.bfloat16)
    head = nn.QuantizedLinear.from_linear(dense, group_size=64, bits=8)
    x = mx.random.normal((1, 40, 512)).astype(mx.bfloat16)
    whole = optimized_affine_linear(head, x)
    assert whole is not None, "the exact verify kernel did not take the 8-bit head"
    sliced = mx.concatenate(
        [optimized_affine_linear(head, x[:, i : i + 8]) for i in range(0, 40, 8)],
        axis=1,
    )
    single = mx.concatenate(
        [optimized_affine_linear(head, x[:, i : i + 1]) for i in range(40)], axis=1
    )
    assert mx.array_equal(whole, sliced).item()
    assert mx.array_equal(whole, single).item()
