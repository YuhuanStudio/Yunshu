"""int8 KV: every int8 store uses one codec (ragged_attention.quantize_kv_pair).

The int8 layouts (Int8KVCache rows, Slots slot pools, the window write in blocks/kv.py) are storage over
one quantizer: the same bf16 K/V gives bit-equal codes and scales whichever path writes them, and
dequantize_kv reproduces bf16(code * scale)."""

import mlx.core as mx
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")

from yunshu_engine.kernels import ragged_attention as ra  # noqa: E402
from yunshu_engine.kernels.int8_kv import Int8KVCache, dequantize_kv  # noqa: E402
from yunshu_engine.round_driver.batch import Slots  # noqa: E402

T = 37
HKV = 2


def _kv(d: int):
    mx.random.seed(1234 + d)
    k = mx.random.normal((1, HKV, T, d)).astype(mx.bfloat16)
    v = mx.random.normal((1, HKV, T, d)).astype(mx.bfloat16)
    mx.eval(k, v)
    return k, v


@pytest.mark.parametrize("d", [64, 128])
def test_a_int8_kv_cache_update_matches_codec(d):
    k, v = _kv(d)
    kq, ks, vq, vs = ra.quantize_kv_pair(k, v)
    cache = Int8KVCache()
    cache.update_and_fetch(k, v)
    got_k = cache.keys[..., :T, :]
    got_v = cache.values[..., :T, :]
    got_ks = cache.k_scales[..., :T, :]
    got_vs = cache.v_scales[..., :T, :]
    assert mx.array_equal(got_k, kq).item()
    assert mx.array_equal(got_v, vq).item()
    assert mx.array_equal(got_ks, ks).item()
    assert mx.array_equal(got_vs, vs).item()


@pytest.mark.parametrize("d", [64, 128])
def test_b_from_kv_bf16_cache_matches_codec(d):
    from mlx_vlm.models.cache import KVCache

    k, v = _kv(d)
    kv = KVCache()
    kv.update_and_fetch(k, v)
    kq, ks, vq, vs = ra.quantize_kv_pair(k, v)
    cache = Int8KVCache.from_kv(kv)
    assert int(cache.offset) == T
    assert mx.array_equal(cache.keys[..., :T, :], kq).item()
    assert mx.array_equal(cache.values[..., :T, :], vq).item()
    assert mx.array_equal(cache.k_scales[..., :T, :], ks).item()
    assert mx.array_equal(cache.v_scales[..., :T, :], vs).item()


@pytest.mark.parametrize("d", [64, 128])
def test_c_slot_pool_round_trip_matches_codec(d):
    from mlx_vlm.models.cache import KVCache

    k, v = _kv(d)
    kv = KVCache()
    kv.update_and_fetch(k, v)
    kq, ks, vq, vs = ra.quantize_kv_pair(k, v)
    cache = Int8KVCache.from_kv(kv)

    slots = Slots(1, "int8")
    slot = slots.alloc()
    slots.reserve(T)
    slots.write_codes(0, slot, cache, T)
    out = slots.read_prefix(0, slot, T)
    assert out is not None and len(out) == 4
    for got, want in zip(out, (kq, vq, ks, vs), strict=False):
        assert got.shape == want.shape
        assert mx.array_equal(got, want).item()


@pytest.mark.parametrize("d", [64, 128])
def test_d_dequantize_is_bf16_of_code_times_scale(d):
    k, _ = _kv(d)
    codes, scales = ra.quantize_kv(k)
    got = dequantize_kv(codes, scales)
    assert got.dtype == mx.bfloat16

    c = np.array(codes).astype(np.float32)
    s = np.repeat(np.array(scales).astype(np.float32), ra.GROUP, axis=-1)
    want = mx.array(c * s).astype(mx.bfloat16)
    assert mx.array_equal(got, want).item()
