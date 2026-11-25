"""PU-4 I-3: the one int8 KV codec (ragged_attention.quantize_kv_pair) against its MLX-ops definition on edge inputs, and the
dequantize -> quantize round trip the standing-cache follow-up relies on (to_bf16_cache -> from_kv returns the same codes and scales)."""

import mlx.core as mx
import pytest

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")

from yunshu_engine.kernels import ragged_attention as ra  # noqa: E402
from yunshu_engine.kernels.int8_kv import Int8KVCache, dequantize_kv, to_bf16_cache  # noqa: E402


def _inputs(hkv, t, d, kind):
    mx.random.seed(7 + t + d)
    x = mx.random.normal((1, hkv, t, d)).astype(mx.float32)
    if kind == "zeros":
        x = mx.zeros_like(x)
    elif kind == "half_zero_groups":
        x = x.reshape(1, hkv, t, d // 32, 32)
        x = mx.concatenate(
            [mx.zeros_like(x[..., :1, :]), x[..., 1:, :]], axis=-2
        ).reshape(1, hkv, t, d)
    elif kind == "ties":  # values that land exactly on .5 code boundaries
        base = mx.arange(d).astype(mx.float32).reshape(1, 1, 1, d) - d / 2
        x = mx.broadcast_to(base, (1, hkv, t, d)) + 0.5
    elif kind == "huge":
        x = x * 3e4
    elif kind == "tiny":
        x = x * 1e-6
    return x.astype(mx.bfloat16)


CASES = [
    (hkv, t, d, kind)
    for hkv, t, d in (
        (1, 1, 64),
        (2, 63, 128),
        (4, 64, 256),
        (1, 65, 256),
        (2, 257, 128),
    )
    for kind in ("normal", "zeros", "half_zero_groups", "ties", "huge", "tiny")
]


@pytest.mark.parametrize("hkv,t,d,kind", CASES)
def test_kernel_equals_the_mlx_definition(hkv, t, d, kind):
    x = _inputs(hkv, t, d, kind)
    kq, ks, vq, vs = ra.quantize_kv_pair(x, x)
    rq, rs = ra.quantize_kv_reference(x)
    assert kq.dtype == mx.int8 and ks.dtype == mx.float16
    assert mx.array_equal(kq, rq).item() and mx.array_equal(ks, rs).item()
    assert mx.array_equal(vq, rq).item() and mx.array_equal(vs, rs).item()


@pytest.mark.parametrize("hkv,t,d", [(1, 1, 128), (2, 63, 256), (2, 65, 256)])
def test_standing_cache_round_trip_returns_the_same_codes(hkv, t, d):
    from mlx_vlm.models.cache import KVCache

    k, v = _inputs(hkv, t, d, "normal"), _inputs(hkv, t, d, "normal") * 2
    kv = KVCache()
    kv.update_and_fetch(k, v)
    first = Int8KVCache.from_kv(kv)
    second = Int8KVCache.from_kv(to_bf16_cache(first))
    n = int(first.offset)
    for a, b in (
        (first.keys, second.keys),
        (first.values, second.values),
        (first.k_scales, second.k_scales),
        (first.v_scales, second.v_scales),
    ):
        assert mx.array_equal(a[..., :n, :], b[..., :n, :]).item()


def test_dequantize_of_the_codec_is_bf16_of_code_times_scale_on_the_edges():
    x = _inputs(2, 65, 256, "huge")
    q, s = ra.quantize_kv(x)
    got = dequantize_kv(q, s)
    want = (
        (
            q.astype(mx.float32).reshape(1, 2, 65, 8, 32)
            * s.astype(mx.float32)[..., None]
        )
        .reshape(1, 2, 65, 256)
        .astype(mx.bfloat16)
    )
    assert mx.array_equal(got, want).item()


def test_dflash_quantize_cache_turns_only_plain_kv_caches_into_int8_row_caches():
    """MS-147 (REAL_DIFFERENCES DFlashBatch._quantize_cache): a joining row's plain KVCache becomes the int8 row cache with the codec's
    codes (the same ``from_kv`` the standing-cache test above relies on); anything else in the list is left as it was."""
    from mlx_vlm.models.cache import KVCache

    from yunshu_engine.arch.qwen35.dflash import DFlashBatch

    kv = KVCache()
    kv.update_and_fetch(_inputs(2, 65, 128, "normal"), _inputs(2, 65, 128, "normal"))
    other = object()
    cache = [kv, other]
    DFlashBatch._quantize_cache(cache)
    assert type(cache[0]) is Int8KVCache and cache[1] is other
    want = Int8KVCache.from_kv(kv)
    assert mx.array_equal(cache[0].keys, want.keys).item()
    assert mx.array_equal(cache[0].k_scales, want.k_scales).item()
