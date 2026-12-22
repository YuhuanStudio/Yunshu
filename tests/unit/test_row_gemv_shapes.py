"""The multi-row bf16 GEMV (kernels.row_lockstep.rows_matmul) equals MLX's one-row GEMV, row for row, on every shape its gate admits.

MLX picks the one-row kernel variant from the shape (matmul.cpp gemv_axbpy): bn = 8 once K >= 16 * N (eight simdgroups split K, a
different summation order), sm 8 / sn 4 for K <= 64. ``supported`` must keep those shapes on the stock call."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from yunshu_engine.kernels import row_lockstep  # noqa: E402

SHAPES = [
    (2048, 2048),
    (256, 2048),
    (11008, 2048),
    (2048, 11008),
    (151936, 2048),
    (128, 2048),
    (64, 2048),
    (256, 4096),
    (512, 8192),
    (128, 4096),
    (4, 128),
    (16, 2048),
    (32, 1024),
    (96, 3072),
    (1536, 2560),
    (10240, 2560),
    (2560, 10240),
    (262144, 2560),
    (8, 4096),
    (4096, 128),
]


# the gate is a table of shapes: a declined shape takes the stock one-row call, so there is nothing to compare there
ADMITTED = [shape for shape in SHAPES if row_lockstep.supported(*shape)]


def test_the_gate_admits_some_shapes():
    assert len(ADMITTED) >= 4, ADMITTED


@pytest.mark.parametrize("n,k", ADMITTED)
def test_rows_equal_the_one_row_stock_gemv_where_the_gate_admits(n, k):
    mx.random.seed(n + k)
    w = (mx.random.normal((n, k)) * 0.05).astype(mx.bfloat16)
    x = mx.random.normal((8, k)).astype(mx.bfloat16)
    ref = mx.concatenate([x[r : r + 1] @ w.T for r in range(8)])
    got = row_lockstep.rows_matmul(w, x)
    mx.eval(ref, got)
    assert bool(mx.array_equal(got, ref)), (
        f"rows_matmul differs from the one-row GEMV at N={n} K={k}"
    )


@pytest.mark.parametrize(
    "n,k", [(512, 8192), (128, 2048), (64, 2048), (8, 4096), (256, 4096)]
)
def test_the_gate_keeps_the_split_k_shapes_on_the_stock_call(n, k):
    assert k >= 16 * n and not row_lockstep.supported(n, k)


def test_the_gate_admits_the_projection_shapes_of_the_generic_models():
    for n, k in [
        (2048, 2048),
        (256, 2048),
        (11008, 2048),
        (2048, 11008),
        (10240, 2560),
        (2560, 10240),
        (262144, 2560),
        (256, 2560),
    ]:
        assert row_lockstep.supported(n, k), (n, k)


@pytest.mark.parametrize(
    "n,k",
    [
        (2048, 2048),
        (256, 2048),
        (11008, 2048),
        (2048, 11008),
        (1536, 2560),
        (512, 1024),
        (128, 1024),
    ],
)
def test_a_biased_projection_equals_the_one_row_nn_linear(n, k):
    """``nn.Linear`` with a bias is one ``addmm`` GEMV (the bias joins the float accumulator before the single rounding)."""
    lin = nn.Linear(k, n, bias=True)
    lin.weight = (lin.weight * 0.05).astype(mx.bfloat16)
    lin.bias = mx.random.normal((n,)).astype(mx.bfloat16)
    x = mx.random.normal((8, k)).astype(mx.bfloat16)
    ref = mx.concatenate([lin(x[r : r + 1]) for r in range(8)])
    got = row_lockstep.rows_matmul(lin.weight, x, lin.bias)
    assert bool(mx.array_equal(got, ref)), (
        f"biased rows_matmul differs from the one-row nn.Linear at N={n} K={k}"
    )
