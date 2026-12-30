"""One order for every prefix-cache lock (``yunshu_engine/apc_locks.py``): a workload over the store, eviction, chunk, restore
and persist paths records which lock is taken while which is held, and any pair against the order fails (R3-STORAGE S2,
R3-CONCURRENCY C1: the disk budget and the chunk references were taken in both orders and stopped the server)."""

from __future__ import annotations

import re
import threading
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from mlx_vlm.apc import _sequence_hash  # noqa: E402

from tests.support.apc_manager_support import _mgr  # noqa: E402
from tests.support.lock_order import Tracker  # noqa: E402
from yunshu_engine import apc_chunks  # noqa: E402
from yunshu_engine.apc import disk_budget  # noqa: E402
from yunshu_engine.apc_locks import ORDER, SITES, rank  # noqa: E402
from yunshu_engine.apc_manager import SpillDiskStore  # noqa: E402

S, BLOCK = 64, 16


@pytest.fixture(autouse=True)
def _small_chunks(monkeypatch):
    monkeypatch.setattr(apc_chunks, "CHUNK_TOKENS", S)


def _cache(n):
    from mlx_vlm.models.cache import ArraysCache, KVCache

    rng = np.random.default_rng(n)
    kv = KVCache()
    kv.keys = mx.array(rng.standard_normal((1, 2, n, 8)).astype(np.float32))
    kv.values = mx.array(kv.keys)
    kv.offset = n
    ac = ArraysCache(2)
    ac.cache = [mx.ones((1, 4)), mx.ones((1, 2, 2, 2))]
    return [ac, kv]


def _tracked(tmp_path, tracker):
    """A manager over a chunked, budgeted SSD store with every cache lock wrapped by name."""
    store = SpillDiskStore(tmp_path, namespace="ns", num_workers=1)
    budget = disk_budget.DiskBudget(
        tmp_path, cap_bytes=0, reserve_pct=0.0, reserve_min_bytes=0
    )
    store.attach_budget(budget)
    store.enable_chunks()
    mgr = _mgr()
    mgr.disk = store
    mgr.memory_reserve_bytes = mgr._prefill_reserve_bytes = 0
    mgr._memory_headroom = lambda: 1 << 40
    w = tracker.wrap
    mgr.lock = w("manager", mgr.lock)
    mgr._persist_lock = w("persist", mgr._persist_lock)
    mgr._plock = w("plock", mgr._plock)
    store._in_flight_lock = w("in_flight", store._in_flight_lock)
    store._index_lock = w("index", store._index_lock)
    budget._lock = w("budget", budget._lock)
    store._chunks.lock = w("chunk_refs", store._chunks.lock)
    store.__dict__["_handoff"] = (w("handoff", threading.Lock()), {})
    store.__dict__["_serve"] = (w("serve", threading.Lock()), {})
    quarantine, epochs, invalid = store._quarantine_state()
    store.__dict__["_quarantines"] = (w("quarantine", quarantine), epochs, invalid)
    store.__dict__["_meta_parse_lock"] = w("meta_parse", threading.Lock())
    lineage = store.__dict__.get("_lineage")
    if lineage is not None:
        lineage.lock = w("lineage", lineage.lock)
    return mgr, store, budget


def _workload(mgr, store, budget):
    keys = []
    for n in (200, 300, 400):
        tokens = tuple(range(1, n + 1))
        key = _sequence_hash(tokens, 0, BLOCK)
        mgr.store_exact_cache(list(tokens), _cache(n), _owned=True)
        mgr._persist_behind(key)
        store.flush()
        keys.append((key, tokens))
    # a quarantined checkpoint: its file goes, a new publication under the same key replaces it
    bad, bad_tokens = keys[0]
    mgr.invalidate_exact([bad])
    mgr.store_exact_cache(list(bad_tokens), _cache(len(bad_tokens)), _owned=True)
    mgr._persist_behind(bad)
    store.flush()
    key, tokens = keys[-1]
    mgr._spill(key, mgr._exact_cache[key]) if key in mgr._exact_cache else None
    mgr._exact_cache.clear()
    mgr.lookup_exact_cache(list(tokens) + [1, 2])
    store.load_exact_cache(key, prefix_len=len(tokens))
    ids = [
        p.name[len(apc_chunks.PREFIX) : -len(apc_chunks.SUFFIX)]
        for p in store.dir.glob(f"*{apc_chunks.SUFFIX}")
    ]
    store._delete_chunks(ids[:2])
    # chunks nothing references: _delete_chunks removes them and tells the budget (the second order of the deadlock)
    orphans = [f"{i:032x}" for i in range(3)]
    for cid in orphans:
        apc_chunks.chunk_path(store.dir, cid).write_bytes(b"x" * 64)
    store._delete_chunks(orphans)
    assert not any(apc_chunks.chunk_path(store.dir, c).exists() for c in orphans)
    budget.cap_bytes = 1
    budget.enforce(keep={"ns"})
    budget.cap_bytes = 0
    mgr.shed_ram(1 << 40)
    mgr.close()


def test_every_cache_lock_pair_is_taken_in_the_documented_order(tmp_path):
    tracker = Tracker()
    mgr, store, budget = _tracked(tmp_path, tracker)
    _workload(mgr, store, budget)
    assert tracker.edges, "the workload took no nested lock: it proves nothing"
    against = sorted(
        (held, taken) for held, taken in tracker.edges if rank(held) >= rank(taken)
    )
    assert not against, f"taken against {ORDER}: {against}"
    # the two locks of the deadlock were both exercised, in the one order
    assert ("budget", "chunk_refs") in tracker.edges
    # removing a quarantined file tells the budget and the chunk references while the quarantine is held
    assert ("quarantine", "budget") in tracker.edges
    assert ("quarantine", "chunk_refs") in tracker.edges


def test_the_check_reports_a_reversed_pair(tmp_path):
    tracker = Tracker()
    a, b = (
        tracker.wrap("chunk_refs", threading.Lock()),
        tracker.wrap("budget", threading.Lock()),
    )
    with a, b:
        pass
    assert [e for e in tracker.edges if rank(e[0]) >= rank(e[1])] == [
        ("chunk_refs", "budget")
    ]


def test_every_lock_the_cache_creates_has_a_place_in_the_order():
    """A new lock in these modules needs a name in ``apc_locks.SITES`` (and so a place in ``ORDER``)."""
    root = Path(apc_chunks.__file__).parent
    files = [
        *root.glob("apc*.py"),
        *(root / "apc").glob("*.py"),
        root / "cache_observation.py",
    ]
    found = {}
    for path in files:
        n = len(re.findall(r"threading\.(?:R?Lock|Condition)\(", path.read_text()))
        if n and path.name != "apc_locks.py":
            found[str(path.relative_to(root))] = n
    assert found == {name: len(locks) for name, locks in SITES.items()}
    assert {lock for locks in SITES.values() for lock in locks} <= set(ORDER)
