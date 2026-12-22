"""``shed_ram`` counts the entry it evicts: the eviction skips a protected front entry, and counting the front one reported
12 GiB freed for a 40 MB eviction (R2-MEMORY M10)."""

from __future__ import annotations

import pytest

from tests.support.apc_manager_support import _mgr

mx = pytest.importorskip("mlx.core")

from mlx_vlm.apc import _cache_nbytes  # noqa: E402
from mlx_vlm.models.cache import KVCache  # noqa: E402


def _kv(n):
    kv = KVCache()
    kv.update_and_fetch(mx.zeros((1, 1, n, 8)), mx.zeros((1, 1, n, 8)))
    mx.eval(kv.keys, kv.values)
    return [kv]


def test_freed_bytes_are_those_of_the_evicted_entry():
    m = _mgr()
    big, small = _kv(4096), _kv(16)
    for ids, cache in (([1] * 4096, big), ([2] * 16, small)):
        assert m.store_exact_cache(ids, cache)
    front = next(iter(m._exact_cache))
    m._exact_cache.protect = lambda key: key == front
    stored = {k: int(_cache_nbytes(e.prompt_cache)) for k, e in m._exact_cache.items()}
    freed = m.shed_ram(1)
    (gone,) = set(stored) - set(m._exact_cache)
    assert gone != front and freed == stored[gone]
