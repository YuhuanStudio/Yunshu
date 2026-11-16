"""The SSD tier's structural check accepts an MTP head layer that is a KVCache subclass (Flash-Next's QSAKVCache)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import mlx.core as mx  # noqa: E402
from mlx_vlm.models.cache import KVCache  # noqa: E402

from yunshu_engine.apc_manager import check_loaded_cache  # noqa: E402


class Sub(KVCache):
    """Stands in for QSAKVCache: a KVCache with extra state."""


def kv(cls, n):
    c = cls()
    c.keys = mx.zeros((1, 2, n, 8))
    c.values = mx.zeros((1, 2, n, 8))
    c.offset = n
    return c


def test_head_layer_subclass_is_accepted_and_foreign_object_is_not():
    n, ids = 5, tuple(range(5))
    template = [kv(KVCache, n)]
    assert check_loaded_cache(ids, [kv(KVCache, n), kv(Sub, n)], template, 2, 8, 1)
    assert not check_loaded_cache(ids, [kv(KVCache, n), object()], template, 2, 8, 1)
    assert "not a KVCache" in check_loaded_cache.last_reason


def test_a_keys_only_latent_cache_is_checked_against_its_own_geometry():
    """GLM-5.3 (MLA): keys (1, 1, n, 512), empty values; the config's 64 kv heads do not apply. Every restart restore
    of the 32K checkpoint was dropped as foreign (cached_tokens 0)."""
    n, ids = 5, tuple(range(5))
    c = KVCache()
    c.keys = mx.zeros((1, 1, n, 512))
    c.values = mx.zeros((1, 1, n, 0))
    c.offset = n
    assert check_loaded_cache(ids, [c], [KVCache()], 64, 128, 0)
    dense = kv(KVCache, n)  # a dense layer still has to match the config's geometry
    assert not check_loaded_cache(ids, [dense], [KVCache()], 4, 8, 0)
