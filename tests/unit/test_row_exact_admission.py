"""Row-exact qmv admission guard (mlx2 1436775): K = 64 / 128 decline.

CPU-only: the guard is pure layout logic, so it runs without Metal. The Metal
parity check at these K values stays on the Mac verification list.
"""

import mlx.core as mx
import mlx.nn as nn
import pytest

from yunshu_engine.kernels import select
from yunshu_engine.kernels.omlx import row_exact_qmv as rq


def _kernel_ok(linear, x):
    return select.accepts(rq._OP, "kernel", x.shape, x.dtype, None, linear=linear)


def _linear(k, bits=4, group_size=32):
    lin = nn.Linear(k, 16, bias=False)
    lin.weight = (mx.random.normal((16, k)) * 0.02).astype(mx.bfloat16)
    q = nn.QuantizedLinear.from_linear(lin, group_size=group_size, bits=bits)
    q.set_dtype(mx.bfloat16)
    return q


@pytest.mark.parametrize("k", [64, 128])
@pytest.mark.parametrize("bits", [4, 8])
def test_quad_k_declines(k, bits):
    q = _linear(k, bits)
    x = mx.zeros((3, k), mx.bfloat16)
    assert _kernel_ok(q, x) is False
    assert rq._plan(q, x, 3) is None


@pytest.mark.parametrize("k", [32, 96, 160, 192, 256, 1024])
def test_other_k_still_admitted(k):
    q = _linear(k)
    assert _kernel_ok(q, mx.zeros((3, k), mx.bfloat16)) is True


def test_declined_layer_takes_exact_per_row_form():
    q = _linear(128)
    x = (mx.random.normal((1, 4, 128)) * 0.5).astype(mx.bfloat16)
    out = rq.quantized_linear(q, x)
    for r in range(4):
        assert mx.array_equal(out[:, r : r + 1], q(x[:, r : r + 1])).item()


def test_group_and_one_row_paths_decline():
    q = _linear(128)
    assert rq._group_plan([q, q], mx.zeros((3, 128), mx.bfloat16), 3) is None
    assert (
        rq.one_row_qmv(q.weight, q.scales, q.biases, 4, 32, "affine", mx.bfloat16, 4)
        is None
    )
    assert frozenset({64, 128}) == rq.STOCK_QUAD_K


@pytest.mark.parametrize(
    ("k", "bits", "gs", "n"),
    [(128, 8, 64, 200), (128, 4, 32, 64), (64, 8, 64, 130), (64, 4, 64, 8)],
)
@pytest.mark.parametrize("rows", [2, 5, 8, 11])
def test_quad_tile_equals_the_one_row_stock_call(k, bits, gs, n, rows):
    lin = nn.Linear(k, n, bias=False)
    lin.weight = (mx.random.normal((n, k)) * 0.05).astype(mx.bfloat16)
    q = nn.QuantizedLinear.from_linear(lin, group_size=gs, bits=bits)
    q.set_dtype(mx.bfloat16)
    x = (mx.random.normal((1, rows, k)) * 0.7).astype(mx.bfloat16)
    before = rq.QUAD_STATS["calls"]
    out = rq.quantized_linear(q, x)
    assert rq.QUAD_STATS["calls"] == before + 1  # the quad tile engaged
    for r in range(rows):
        assert mx.array_equal(out[:, r : r + 1], q(x[:, r : r + 1])).item()
