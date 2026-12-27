"""Coverage checks bound prefix comparisons while eviction holds the manager lock."""

import random
import threading
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
from mlx_vlm.models.cache import ArraysCache, KVCache, RotatingKVCache  # noqa: E402

from tests.support.apc_manager_support import _mgr  # noqa: E402
from yunshu_engine import apc_manager as apc  # noqa: E402


def _disk():
    return SimpleNamespace(_index_lock=threading.Lock(), _exact_index={})


def _entry(ids, extra=0, cache=None):
    return SimpleNamespace(token_ids=ids, extra_hash=extra, prompt_cache=cache or [])


def test_256_checkpoints_bound_token_comparisons_under_lock(monkeypatch):
    m, disk = _mgr(), _disk()
    m.lock = threading.RLock()
    ids = tuple(range(8192))
    for i in range(256):
        m._exact_cache[i] = _entry(ids + tuple(range(i + 1)))
    compare = apc.np.array_equal

    work = []

    def counted(a, b):
        work.append(len(a))
        return compare(a, b)

    monkeypatch.setattr(apc.np, "array_equal", counted)
    # Evictions call the method while already holding this reentrant lock.
    with m.lock:
        assert m._covered_elsewhere(disk, -1, _entry(ids, cache=[ArraysCache(2)]))
    assert sum(work) <= 3 * (len(ids) + 256), work


def _reference(key, entry, candidates, protected):
    """Legacy coverage rule, with Python tuple prefixes rather than compact arrays."""
    ids = tuple(entry.token_ids)
    if not ids or key in protected:
        return False
    longer = {
        k: tuple(e.token_ids)
        for k, e in candidates.items()
        if e.extra_hash == entry.extra_hash
        and len(e.token_ids) > len(ids)
        and tuple(e.token_ids[: len(ids)]) == ids
    }
    if not longer:
        return False
    if apc._upstream_apc._dense_checkpoint_trimmable(entry.prompt_cache, len(ids)):
        return True
    for cover in longer.values():
        inside = [key] + [
            k
            for k, other in longer.items()
            if len(other) < len(cover) and cover[: len(other)] == other
        ]
        free = [k for k in inside if k not in protected]
        if free and key != max(
            free, key=lambda k: len(ids) if k == key else len(longer[k])
        ):
            return True
    return False


def test_fixed_seed_5000_sets_all_cache_kinds():
    rng = random.Random(518156)
    m, disk = _mgr(), _disk()
    caches = [
        [],
        [ArraysCache(2)],
        [RotatingKVCache(max_size=16)],
        [ArraysCache(2), KVCache()],
    ]
    dense = {}
    for length in range(65):
        c = KVCache()
        c.keys = mx.zeros((1, 1, length, 1))
        c.values = c.keys
        c.offset = length
        dense[length] = [c]
    trimmability = set()
    for trial in range(5000):
        m._exact_cache.clear()
        m._head_keys.clear()
        base = tuple(rng.randrange(8) for _ in range(rng.randrange(0, 65)))
        cache = caches[trial % len(caches)] or dense[len(base)]
        entry = _entry(base, rng.randrange(2), cache)
        trimmability.add(
            apc._upstream_apc._dense_checkpoint_trimmable(cache, len(base))
        )
        candidates = {}
        for k in range(rng.randrange(1, 24)):
            ids = base + tuple(rng.randrange(8) for _ in range(rng.randrange(1, 32)))
            if rng.randrange(3) == 0:
                ids = tuple(rng.randrange(8) for _ in ids)
            candidates[k] = _entry(ids, rng.randrange(2))
            if rng.randrange(5) == 0:
                m._head_keys.add(k)
        # Same candidate precedence as production: RAM, in flight, then parsed disk.
        for k, e in candidates.items():
            if k % 3 == 0:
                m._exact_cache[k] = e
        disk._serve = (
            threading.Lock(),
            {
                k: (e.token_ids, [], e.extra_hash)
                for k, e in candidates.items()
                if k % 3 == 1
            },
        )
        disk._exact_index = {k: None for k in candidates if k % 3 == 2}
        disk._exact_meta_by_hash = {
            k: (None, (e.token_ids, e.extra_hash))
            for k, e in candidates.items()
            if k % 3 == 2
        }
        if rng.randrange(7) == 0:
            m._head_keys.add(-1)
        assert m._covered_elsewhere(disk, -1, entry) == _reference(
            -1, entry, candidates, m._head_keys
        ), trial

    assert trimmability == {True, False}
