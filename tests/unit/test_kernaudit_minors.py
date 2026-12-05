"""kernaudit minors: lane_matmul preconditions (dtype, packed layouts, group multiple, M == 0) and the int8 KV codec on
non-finite input (a group holding a NaN / inf stores a NaN scale and zero codes, so it dequantizes to NaN)."""

import mlx.core as mx
import pytest

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")

from yunshu_engine.kernels import ragged_attention as ra  # noqa: E402
from yunshu_engine.kernels.tensorfold import lane_qmm  # noqa: E402


def _weight(n=64, k=128, bits=4, group=64):
    w = mx.random.normal((n, k)).astype(mx.bfloat16)
    q, s, b = mx.quantize(w, group_size=group, bits=bits)
    return q, lane_qmm.pack_scales(s, b)


def test_lane_matmul_empty_rows_returns_empty():
    q, sbt = _weight()
    y = lane_qmm.lane_matmul(mx.zeros((0, 128), mx.bfloat16), q, sbt)
    mx.eval(y)
    assert y.shape == (0, 64) and y.dtype == mx.bfloat16
    y = lane_qmm.lane_matmul(mx.zeros((2, 0, 128), mx.bfloat16), q, sbt)
    assert y.shape == (2, 0, 64)


def test_lane_matmul_rejects_non_bf16_input():
    q, sbt = _weight()
    with pytest.raises(ValueError, match="bfloat16"):
        lane_qmm.lane_matmul(mx.zeros((1, 128), mx.float16), q, sbt)


def test_lane_matmul_rejects_mismatched_scales():
    q, sbt = _weight()
    with pytest.raises(ValueError, match="packed scales"):
        lane_qmm.lane_matmul(mx.zeros((1, 128), mx.bfloat16), q, sbt[:1])


def test_lane_matmul_rejects_non_group_multiple_k():
    q, sbt = _weight(k=96, group=32)
    with pytest.raises(ValueError, match="multiple of the group"):
        lane_qmm.lane_matmul(mx.zeros((1, 96), mx.bfloat16), q, sbt, group=64)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_quantize_kv_pair_non_finite_group_is_nan(bad):
    k = mx.random.normal((1, 2, 3, 64)).astype(mx.float32)
    k[0, 1, 2, 5] = bad
    k = k.astype(mx.bfloat16)
    kq, ks, vq, vs = ra.quantize_kv_pair(k, k)
    rq, rs = ra.quantize_kv_reference(k)
    mx.eval(kq, ks, rq, rs)
    ks_f, rs_f = ks.astype(mx.float32), rs.astype(mx.float32)
    bad_group = mx.isnan(ks_f)
    # the group of element 5, no other
    assert int(bad_group.sum()) == 1 and bool(bad_group[0, 1, 2, 0])
    assert bool(mx.all(kq[0, 1, 2, :32] == 0))
    assert bool(mx.all(mx.isnan(rs_f) == bad_group)) and bool(mx.array_equal(kq, rq))
    deq = kq.astype(mx.float32)[0, 1, 2, :32] * ks_f[0, 1, 2, 0]
    assert bool(mx.all(mx.isnan(deq)))
    # untouched groups keep finite codes and scales
    assert bool(mx.all(mx.isfinite(ks_f[0, 0])))
