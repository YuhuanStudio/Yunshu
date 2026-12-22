"""Nothing a request's cache passes through may leave a reference cycle behind.

12-23: ``own_cache`` had a nested function that called itself. Its closure is a cycle holding the cache it was given,
so each turn's K/V stayed until a full collection (the server defers those): a chat of 20 turns to 171K tokens held one
copy of the context per turn, 35 -> 100 GB. These tests run with the collector off: only reference counting frees.
"""

from __future__ import annotations

import gc
import weakref

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from mlx_vlm.models.cache import ArraysCache, KVCache  # noqa: E402


@pytest.fixture(autouse=True)
def no_collector():
    gc.collect()
    gc.disable()
    yield
    gc.enable()


def _kv() -> KVCache:
    cache = KVCache()
    cache.keys = mx.zeros((1, 2, 64, 4))
    cache.values = mx.zeros((1, 2, 64, 4))
    cache.offset = 10
    return cache


def test_owning_a_cache_leaves_the_original_to_be_freed():
    from yunshu_engine.apc_manager import own_cache

    cache = _kv()
    gone = weakref.ref(cache)
    owned = own_cache(cache)
    del cache
    assert gone() is None, "the original cache is still referenced"
    assert owned.offset == 10


def test_a_native_restore_leaves_the_checkpoint_it_read_to_be_freed():
    from yunshu_engine.kernels.cache_restore import clone_native_restore

    cache = _kv()
    gone = weakref.ref(cache)
    restored = clone_native_restore(cache, min_capacity_tokens=32, eval_targets=[])
    del cache
    assert restored is not None
    assert gone() is None, "the restored checkpoint is still referenced"


def test_flattening_a_call_leaves_no_cycle_around_its_arrays():
    from yunshu_engine.kernels import moe_rows

    held = ArraysCache(1)
    gone = weakref.ref(held)
    leaves, spec = moe_rows.flatten(([held.__dict__.get("none"), 3], {"a": 1}))
    assert moe_rows.unflatten(spec, leaves) == ([None, 3], {"a": 1})
    del held
    assert gone() is None
    assert gc.collect() == 0, "flatten / unflatten left cyclic garbage"


def test_planning_a_draft_tree_leaves_no_cycle_around_the_guide():
    from yunshu_engine.constrained_spec import plan_tree

    class Guide:
        words = 1

        def mask(self):
            import numpy as np

            return np.full(1, -1, dtype=np.int32)

        def checkpoint(self):
            return 0

        def restore(self, _):
            pass

        def feed(self, _):
            return True

    guide = Guide()
    gone = weakref.ref(guide)
    plan_tree(guide, [1, 2, 3], [-1, 0, 1])
    del guide
    assert gone() is None
