"""A one-row lane projection sums its input's groups inside the main kernel (no xsum dispatch); every output bit equals the
separate-xsum path and the same row inside a wider call. M5 fragment variant only (the portable variant keeps the xsum dispatch)."""

import pytest

mx = pytest.importorskip("mlx.core")

from yunshu_engine.kernels.tensorfold import lane_qmm  # noqa: E402

pytestmark = pytest.mark.skipif(
    not lane_qmm.ready(),
    reason="lane tensor-op arithmetic self-test failed on this GPU / Metal compiler",
)


def _weight(n, k, tiled, seed=3):
    mx.random.seed(seed)
    w = (mx.random.normal((n, k)) * 0.05).astype(mx.bfloat16)
    weight, scales, biases = mx.quantize(w, group_size=64, bits=4)
    sbt = lane_qmm.pack_scales(scales, biases)
    if tiled:
        weight = lane_qmm.tile_weight(weight, lane_qmm.NT, 64, bits=4)
    return weight, sbt


@pytest.mark.parametrize("tiled", [True, False])
@pytest.mark.parametrize(
    "n,k", [(512, 1024), (4096, 4096), (4096, 12288), (12288, 4096), (96, 320)]
)
def test_one_row_in_kernel_sums_equal_the_xsum_path(n, k, tiled):
    if n % lane_qmm.NT:
        pytest.skip("tiled weights need N a multiple of 32")
    weight, sbt = _weight(n, k, tiled)
    mx.random.seed(7)
    x = (mx.random.normal((1, k)) * 2.0).astype(mx.bfloat16)
    lane_qmm._xs_cache.clear()
    lane_qmm.SELF_SUM[0] = False
    try:
        want = lane_qmm.lane_matmul(x, weight, sbt, tiled=tiled)
        lane_qmm._xs_cache.clear()
    finally:
        lane_qmm.SELF_SUM[0] = True
    got = lane_qmm.lane_matmul(x, weight, sbt, tiled=tiled)
    wide = lane_qmm.lane_matmul(
        mx.concatenate([x, x * 0.5, x * -1.0]), weight, sbt, tiled=tiled
    )
    mx.eval(want, got, wide)
    assert mx.array_equal(got, want).item()
    assert mx.array_equal(
        got, wide[:1]
    ).item()  # a row's bits do not depend on how many rows share the call


def test_the_xsum_dispatch_is_gone_for_one_row_on_m5_and_kept_elsewhere():
    """M5 fragment variant: the in-kernel path engages for M == 1 and not for M == 2 (the xsum cache stays empty for one row).
    Portable variant (M3): the path is declined, M == 1 still goes through the xsum dispatch."""
    weight, sbt = _weight(512, 1024, True)
    x = mx.zeros((1, 1024), mx.bfloat16)
    lane_qmm._xs_cache.clear()
    mx.eval(lane_qmm.lane_matmul(x, weight, sbt, tiled=True))
    in_kernel = lane_qmm._VARIANT == "m5" and lane_qmm._self_sum_ok(True)
    assert (not lane_qmm._xs_cache) == in_kernel
    lane_qmm._xs_cache.clear()
    mx.eval(
        lane_qmm.lane_matmul(mx.zeros((2, 1024), mx.bfloat16), weight, sbt, tiled=True)
    )
    assert lane_qmm._xs_cache
