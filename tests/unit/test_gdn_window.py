"""One GDN window recurrence source: the in-kernel-gates variant (tree verify) equals the precomputed-gates variant
(DFlash fast tree) on a chain, bit for bit, at widths inside and past one simdgroup."""

import mlx.core as mx
import pytest

from yunshu_engine.arch.qwen35.dflash_plan import FastShape
from yunshu_engine.arch.qwen35.kernels import gdn_replay

HK, HV, DK, DV = 2, 4, 128, 64


class _Layer:
    num_k_heads, num_v_heads, head_k_dim, head_v_dim = HK, HV, DK, DV

    def __init__(self):
        mx.random.seed(3)
        self.A_log = mx.random.normal((HV,)).astype(mx.bfloat16)
        self.dt_bias = mx.random.normal((HV,)).astype(mx.bfloat16)


@pytest.mark.parametrize("w", [1, 2, 8, 32])
def test_in_kernel_gates_equal_precomputed_gates_on_a_chain(w):
    layer = _Layer()
    mx.random.seed(w)
    q = mx.random.normal((1, w, HK, DK)).astype(mx.bfloat16)
    k = (0.1 * mx.random.normal((1, w, HK, DK))).astype(mx.bfloat16)
    v = mx.random.normal((1, w, HV, DV)).astype(mx.bfloat16)
    a = mx.random.normal((1, w, HV)).astype(mx.bfloat16)
    b = mx.random.normal((1, w, HV)).astype(mx.bfloat16)
    state = mx.random.normal((1, HV, DV, DK)).astype(mx.float32)
    parents = mx.arange(-1, w - 1, dtype=mx.int32)
    raw, raw_rows = gdn_replay.window(layer, state, q, k, v, a, b, parents)
    shape = FastShape(parents, w - 1, is_chain=True)
    pre, pre_rows = shape.gdn_forward(layer, state, q, k, v, a, b)
    assert mx.array_equal(raw, pre).item()
    assert raw_rows.gates is None and pre_rows.gates is not None
