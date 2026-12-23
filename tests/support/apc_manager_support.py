"""Shared helpers of test_apc_manager.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_vlm.models.cache import ArraysCache, KVCache  # noqa: E402

from yunshu_engine.apc_manager import (  # noqa: E402
    YunshuAPCManager,
)

IM_START, USER = 900, 901


def _cache(n: int):
    """A hybrid-style prompt cache: recurrent state + dense KV of n tokens."""
    rec = ArraysCache(2)
    rec.cache = [mx.ones((1, 4, 8)), mx.ones((1, 2, 3)) * n]
    kv = KVCache()
    # every cell names its position and dimension, and V differs from K: a wrong slice, donor or swap changes bits.
    # Position only (not n), so two lengths agree on their shared prefix.
    keys = (mx.arange(n)[:, None] * 4 + mx.arange(4)[None, :]).astype(mx.float32)
    keys = keys.reshape(1, 1, n, 4)
    kv.update_and_fetch(keys, -keys - 0.5)
    mx.eval(rec.cache, kv.keys, kv.values)
    return [rec, kv]


def _mgr(**kw):
    return YunshuAPCManager(
        num_blocks=8,
        block_size=16,
        overrides={"memory_max_gb": 1},
        head_marker=(IM_START, USER),
        **kw,
    )


def _prompt(head, body, extra=()):
    """system turn (head tokens) + user turn (body tokens)."""
    return [7, 7, *head, IM_START, USER, *body, *extra]


def _coordinator(m):
    from types import SimpleNamespace

    from yunshu_engine.apc_manager import _Coordinator

    c = object.__new__(_Coordinator)
    c.manager = m
    c.model = None
    c.plan = SimpleNamespace(
        restorable=True, strategy="checkpoint", legacy_mode="exact"
    )
    return c
