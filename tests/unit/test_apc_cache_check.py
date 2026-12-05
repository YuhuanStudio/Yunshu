"""The SSD validator reads the geometry from the cache objects: a family with a second attention geometry or a windowed sink cache
keeps its read-back checkpoints (the old validator pinned one kv_heads / head_dim from the config and dropped them)."""

from __future__ import annotations

import pytest

pytest.importorskip("mlx.core")
import mlx.core as mx  # noqa: E402
from mlx_vlm.models.cache import (  # noqa: E402
    AttentionSinkKVCache,
    CacheList,
    KVCache,
    RotatingKVCache,
)

from yunshu_engine import apc_cache_check  # noqa: E402
from yunshu_engine.apc_manager import check_loaded_cache  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def _kv(cls, n, heads, dim, *args):
    c = cls(*args)
    k = mx.ones((1, heads, n, dim), dtype=mx.bfloat16)
    c.update_and_fetch(k, k)
    return c


def _gemma_like(n):
    """Local layers kv_heads 8 / head_dim 256, a global layer kv_heads 2 / head_dim 512 (Gemma-4's two geometries)."""
    return [_kv(KVCache, n, 8, 256), _kv(KVCache, n, 2, 512), _kv(KVCache, n, 8, 256)]


def _template():
    return [KVCache(), KVCache(), KVCache()]


def test_two_geometries_pass_with_no_config_pin_and_failed_with_the_old_pin():
    ids = list(range(40))
    cache = _gemma_like(40)
    assert apc_cache_check.Validator(_template())(ids, cache)
    # the old validator's single pin (config.head_dim 256, num_key_value_heads 8) refused the global layer
    assert not check_loaded_cache(ids, cache, _template(), kv_heads=8, head_dim=256)


def test_learned_geometry_refuses_a_layer_that_disagrees_with_its_model():
    v = apc_cache_check.Validator(_template())
    v.learn(_gemma_like(10))
    assert v(list(range(40)), _gemma_like(40))
    foreign = _gemma_like(40)
    foreign[1] = _kv(KVCache, 40, 8, 256)
    assert not v(list(range(40)), foreign)
    assert "layer (1,)" in v.last_reason


def test_nothing_learned_still_checks_structure():
    v = apc_cache_check.Validator(_template())
    ids = list(range(40))
    assert not v(ids[:30], _gemma_like(40))  # offset 40 against 30 tokens
    assert not v(ids, [_kv(KVCache, 40, 8, 256)] * 2)  # layer count
    skewed = _gemma_like(40)
    skewed[0].values = skewed[0].values[:, :4]
    assert not v(ids, skewed)


def test_windowed_attention_sink_checkpoint_past_its_window_passes():
    """Inkling's loop layers: offset counts every token, the stored rows are the last ``window``."""
    n, window = 300, 64
    sink = AttentionSinkKVCache(max_size=window)
    k = mx.ones((1, 8, n, 128), dtype=mx.bfloat16)
    sink.update_and_fetch(k, k)
    loaded = AttentionSinkKVCache(max_size=window)
    loaded.state = sink.state
    loaded.offset = n
    assert loaded.keys.shape[2] == window
    template = [CacheList(AttentionSinkKVCache(max_size=window), KVCache())]
    layer = CacheList(loaded, _kv(KVCache, n, 8, 128))
    assert apc_cache_check.Validator(template)(list(range(n)), [layer]), (
        apc_cache_check.Validator(template).last_reason
    )
    bad = AttentionSinkKVCache(max_size=window)
    bad.update_and_fetch(
        mx.ones((1, 8, 10, 128), dtype=mx.bfloat16),
        mx.ones((1, 8, 10, 128), dtype=mx.bfloat16),
    )
    assert not apc_cache_check.Validator(template)(
        list(range(n)), [CacheList(bad, _kv(KVCache, n, 8, 128))]
    )


def test_rotating_ring_metadata_is_still_checked():
    n, window = 30, 8
    ring = _kv(RotatingKVCache, n, 4, 64, window)
    template = [RotatingKVCache(max_size=window)]
    assert apc_cache_check.Validator(template)(list(range(n)), [ring])
    assert not apc_cache_check.Validator(template)(list(range(n + 1)), [ring])
    assert not apc_cache_check.Validator([RotatingKVCache(max_size=16)])(
        list(range(n)), [ring]
    )
