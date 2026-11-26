"""Shared helpers of test_apc_write_behind.py (in tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import mlx.core as mx
from mlx_vlm.models.cache import ArraysCache, KVCache

from yunshu_engine.apc_manager import SpillDiskStore, YunshuAPCManager


def _cache(n: int):
    rec = ArraysCache(2)
    rec.cache = [mx.ones((1, 4, 8)), mx.ones((1, 2, 3)) * n]
    kv = KVCache()
    kv.update_and_fetch(mx.ones((1, 1, n, 4)), mx.ones((1, 1, n, 4)))
    mx.eval(rec.cache, kv.keys, kv.values)
    return [rec, kv]


def _disk_mgr(tmp_path, **kw):
    disk = SpillDiskStore(tmp_path, namespace="t", num_workers=1, max_bytes=1 << 30)
    return YunshuAPCManager(
        num_blocks=8,
        block_size=16,
        disk=disk,
        overrides={"memory_max_gb": 1},
        head_marker=(900, 901),
        **kw,
    )


def _files(tmp_path):
    return sorted(p.name for p in tmp_path.rglob("*.safetensors"))


def _ids(base, n=96):
    return list(range(base, base + n))
