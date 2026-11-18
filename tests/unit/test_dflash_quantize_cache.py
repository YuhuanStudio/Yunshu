"""DFlashBatch._quantize_cache: bf16 attention KVCache entries become Int8KVCache rows (one codec).

Every KVCache entry is replaced by an Int8KVCache whose codes and scales are bit-equal to
ragged_attention.quantize_kv_pair of the same bf16 K/V; non-KVCache entries (e.g. GDN state) are
left as the same object."""

import pytest

import mlx.core as mx

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")

from mlx_vlm.models.cache import KVCache  # noqa: E402

from yunshu_engine.arch.qwen35.dflash import DFlashBatch  # noqa: E402
from yunshu_engine.kernels import ragged_attention as ra  # noqa: E402
from yunshu_engine.kernels.int8_kv import Int8KVCache  # noqa: E402

T = 37
HKV = 2
D = 64


def test_quantize_cache_replaces_kv_entries_and_keeps_others():
    mx.random.seed(4321)
    k = mx.random.normal((1, HKV, T, D)).astype(mx.bfloat16)
    v = mx.random.normal((1, HKV, T, D)).astype(mx.bfloat16)
    k2 = mx.random.normal((1, HKV, T, D)).astype(mx.bfloat16)
    v2 = mx.random.normal((1, HKV, T, D)).astype(mx.bfloat16)
    mx.eval(k, v, k2, v2)

    kv0 = KVCache()
    kv0.update_and_fetch(k, v)
    other = object()
    kv2 = KVCache()
    kv2.update_and_fetch(k2, v2)
    lst = [kv0, other, kv2]

    DFlashBatch._quantize_cache(lst)

    assert len(lst) == 3
    assert type(lst[0]) is Int8KVCache
    assert type(lst[2]) is Int8KVCache
    assert lst[1] is other

    for cache, (kk, vv) in ((lst[0], (k, v)), (lst[2], (k2, v2))):
        kq, ks, vq, vs = ra.quantize_kv_pair(kk, vv)
        assert cache.offset == T
        got = (
            cache.keys[..., :T, :],
            cache.k_scales[..., :T, :],
            cache.values[..., :T, :],
            cache.v_scales[..., :T, :],
        )
        for actual, expected in zip(got, (kq, ks, vq, vs), strict=True):
            assert actual.dtype == expected.dtype
            assert actual.shape == expected.shape
            assert bool(mx.array_equal(actual, expected))
