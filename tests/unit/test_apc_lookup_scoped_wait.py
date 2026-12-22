"""SPEC-65b Q1: a long lookup waits only for the in-flight handoff files its hit can use.

The old wait joined the whole writer queue whenever any handoff was outstanding: production
12-19 23:18/23:48 stalled the driver thread 2.3-4.0 s on 333K-365K-token lookups waiting for
handoffs the hit could not use (worst on record: a 35.8 s lookup), and the clean after2 probe's
case (a) waited 2085 ms for its predecessor's files while a 190464-token RAM hit already existed.
The scoped wait skips entirely when the RAM tier covers the boundary the hit needs, and otherwise
waits only for the files longer than what RAM covers -- or exactly the boundary a caller demands
(the 12-12 incident class: the covering file is in flight, so that file alone is waited for).
"""

import threading
import time

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.apc_manager_support import _cache, _mgr  # noqa: E402
from yunshu_engine import apc_manager, engagement  # noqa: E402

BIG = 40000  # >= HANDOFF_WAIT_MIN_TOKENS, so the wait gate applies


def _disk(marks):
    """The real SpillDiskStore mark machinery on an ``object.__new__`` (no directory needed):
    marks = {cache_hash: (size, n_tokens)}. ``wait_handoffs`` records the hashes it was asked
    for instead of waiting; ``flush`` records the old unscoped join, which must never run again."""
    disk = object.__new__(apc_manager.SpillDiskStore)
    disk.__dict__["_handoff"] = (
        threading.Lock(),
        {h: (s, n, threading.Event()) for h, (s, n) in marks.items()},
    )
    disk.waits = []
    disk.prefix_waits = []
    disk.flushes = 0

    def wait_handoffs(hashes, timeout_s=apc_manager.HANDOFF_WAIT_MAX_S):
        disk.waits.append(sorted(hashes))
        return 0.0, []

    def wait_scoped(hands, prefix_targets, timeout_s=apc_manager.HANDOFF_WAIT_MAX_S):
        # SPEC-66 integration (lead 08:4x): the lookup's ONE bounded wait now goes through
        # wait_scoped -- the handoff files (SPEC-65b Q1) plus the queued prefix writes
        # (SPEC-66) in a single deadline. Record both sets instead of waiting on the real
        # (never-set) events.
        disk.waits.append(sorted(hands))
        disk.prefix_waits.append(sorted(n for n, _ev in prefix_targets))
        # The tests that judge what happens AFTER a landed wait set disk.wait_result.
        return getattr(disk, "wait_result", (0.0, 0))

    def flush():
        disk.flushes += 1

    disk.wait_handoffs = wait_handoffs
    disk.wait_scoped = wait_scoped
    disk.flush = flush
    disk.find_exact_prefix = lambda *a, **k: None
    return disk


def _manager_with_ram(ids, n_ram, extra_hash=7):
    manager = _mgr()
    manager.store_exact_cache(ids[:n_ram], _cache(n_ram), extra_hash=extra_hash)
    return manager


@pytest.fixture
def miss_lookup(monkeypatch):
    """The upstream (base) match reads as a miss: these tests judge the wait decision, not the match."""
    monkeypatch.setattr(
        apc_manager.APCManager, "lookup_exact_cache", lambda self, *a, **k: (None, 0)
    )


def test_ram_covered_exact_boundary_skips_the_wait(miss_lookup):
    ids = list(range(BIG))
    manager = _manager_with_ram(ids, 30000)
    disk = _disk({101: (1 << 30, 20000), 102: (1 << 30, 35000)})
    manager.disk = disk
    with engagement.untraced():
        before = engagement._counts.get("apc_lookup_wait_ram_covered", 0)
        manager._lookup_exact_cache(
            ids, extra_hash=7, max_prefix_tokens=30000, min_prefix_tokens=29999
        )
        assert engagement._counts.get("apc_lookup_wait_ram_covered", 0) == before + 1
    assert disk.waits == [] and disk.flushes == 0


def test_open_ended_lookup_waits_only_for_files_beyond_ram(miss_lookup):
    ids = list(range(BIG))
    manager = _manager_with_ram(ids, 30000)
    disk = _disk({101: (1 << 30, 20000), 102: (1 << 30, 35000)})
    manager.disk = disk
    manager._lookup_exact_cache(ids, extra_hash=7, max_prefix_tokens=BIG - 1)
    # 102 (35000 > the RAM tier's 30000) is the covering file; 101 (20000 <= 30000) finishes
    # behind the hit -- the old code waited for the whole queue, including 101
    assert disk.waits == [[102]] and disk.flushes == 0


def test_a_beyond_need_handoff_is_not_waited(miss_lookup):
    # lead 09:5x ruling: a file LONGER than the lookup's own need cannot serve its hit (the
    # restore is bounded by need) — waiting for it only buys restore headroom, which is
    # admission's job (SPEC-67), not a driver-thread stall. Post-deploy evidence: 6.6 s and
    # 1.3 s stalls; a 356048-hit waiting an 892224-token write. Only n_tokens in
    # (ram_best, need] is waited for.
    ids = list(range(BIG))
    manager = _manager_with_ram(ids, 30000)
    disk = _disk({102: (1 << 30, 35000)})
    manager.disk = disk
    with engagement.untraced():
        before = engagement._counts.get("apc_lookup_wait_no_target", 0)
        manager._lookup_exact_cache(ids, extra_hash=7, max_prefix_tokens=32000)
        assert engagement._counts.get("apc_lookup_wait_no_target", 0) == before + 1
    # 35000 > need 32000: the covering file cannot serve the hit -- no wait at all
    assert disk.waits == [] and disk.flushes == 0


def test_exact_boundary_file_is_waited_even_under_a_longer_ram_entry(miss_lookup):
    # the decode-tail class: RAM holds a 30000-token prompt checkpoint, but the lookup demands
    # exactly a 28000-token reply-cache boundary whose file is the one in flight
    ids = list(range(BIG))
    manager = _manager_with_ram(ids, 30000)
    disk = _disk({102: (1 << 30, 28000)})
    manager.disk = disk
    manager._lookup_exact_cache(
        ids, extra_hash=7, max_prefix_tokens=28000, min_prefix_tokens=27999
    )
    assert disk.waits == [[102]] and disk.flushes == 0


def test_nothing_beyond_ram_skips(miss_lookup):
    ids = list(range(BIG))
    manager = _manager_with_ram(ids, 30000)
    disk = _disk({101: (1 << 30, 20000)})
    manager.disk = disk
    with engagement.untraced():
        before = engagement._counts.get("apc_lookup_wait_no_target", 0)
        manager._lookup_exact_cache(ids, extra_hash=7, max_prefix_tokens=BIG - 1)
        assert engagement._counts.get("apc_lookup_wait_no_target", 0) == before + 1
    assert disk.waits == [] and disk.flushes == 0


def test_short_lookups_never_wait(miss_lookup):
    ids = list(range(1000))
    manager = _manager_with_ram(ids, 900)
    disk = _disk({102: (1 << 30, 950)})
    manager.disk = disk
    manager._lookup_exact_cache(ids, extra_hash=7, max_prefix_tokens=999)
    assert disk.waits == [] and disk.flushes == 0


def test_canonical_path_uses_its_own_ram_grid_coverage(monkeypatch, miss_lookup):
    from yunshu_engine.apc_manager import _CANONICAL_LOOKUP

    ids = list(range(BIG))
    manager = _manager_with_ram(ids, 30000)
    policy = (id(manager), 64, 0, 0, frozenset(), 0)

    # n=35000 found on the disk index, the RAM grid covers 30000: not covered, and the in-flight
    # 35000 file is waited for (its bytes also eat the headroom the SSD restore needs)
    disk = _disk({102: (1 << 30, 35000)})
    manager.disk = disk
    monkeypatch.setattr(manager, "_canonical_bounds", lambda *a, **k: (35000, 30000))
    token = _CANONICAL_LOOKUP.set(policy)
    try:
        manager._lookup_exact_cache(ids, extra_hash=7, max_prefix_tokens=BIG - 1)
    finally:
        _CANONICAL_LOOKUP.reset(token)
    assert disk.waits == [[102]] and disk.flushes == 0

    # the RAM grid itself covers the boundary: skip entirely
    disk2 = _disk({102: (1 << 30, 35000)})
    manager.disk = disk2
    monkeypatch.setattr(manager, "_canonical_bounds", lambda *a, **k: (30000, 30000))
    token = _CANONICAL_LOOKUP.set(policy)
    try:
        with engagement.untraced():
            before = engagement._counts.get("apc_lookup_wait_ram_covered", 0)
            manager._lookup_exact_cache(ids, extra_hash=7, max_prefix_tokens=BIG - 1)
            assert (
                engagement._counts.get("apc_lookup_wait_ram_covered", 0) == before + 1
            )
    finally:
        _CANONICAL_LOOKUP.reset(token)
    assert disk2.waits == [] and disk2.flushes == 0


def test_a_queued_tip_write_alone_opens_the_wait(miss_lookup):
    """SPEC-66 defect 2 (prod 12-20 12:37:47): the tip's persist is a NORMAL write-behind
    queue write with no handoff mark — the outstanding-bytes gate alone let the lookup miss
    the queued tip and serve an older entry while the prefetch ticket had already built its
    arrays. A queued prefix write opens the wait by itself."""
    ids = list(range(BIG))
    manager = _manager_with_ram(ids, 30000)
    disk = _disk({})  # no handoff marks: outstanding bytes = 0
    manager.disk = disk
    disk.queued_write_count = lambda: 1
    disk.queued_useful_writes = lambda *a, **k: [(35000, threading.Event())]
    manager._lookup_exact_cache(ids, extra_hash=7, max_prefix_tokens=BIG - 1)
    assert disk.prefix_waits == [[35000]] and disk.flushes == 0


def test_the_wait_extends_the_canonical_boundary(monkeypatch, miss_lookup):
    """The canonical boundary locks BEFORE the wait ("require this exact boundary"), so a wait
    that lands the file could not extend the served boundary (prod 12-20 12:37:47: the lookup
    served 184635 while the ticket had just built the 190592 tip). After a landed wait the
    canonical bounds are re-scanned and the locked boundary EXTENDED — never shrunk."""
    from yunshu_engine.apc_manager import _CANONICAL_LOOKUP

    ids = list(range(BIG))
    manager = _manager_with_ram(ids, 30000)
    policy = (id(manager), 64, 0, 0, frozenset(), 0)
    disk = _disk({})
    manager.disk = disk
    disk.queued_write_count = lambda: 1
    disk.queued_useful_writes = lambda *a, **k: [(35000, threading.Event())]
    disk.wait_result = (12.0, 0)  # the wait landed
    seen = {}

    def rec_lookup(self, *a, **k):
        seen.update(k)
        return (None, 0)

    monkeypatch.setattr(apc_manager.APCManager, "lookup_exact_cache", rec_lookup)
    calls = {"n": 0}

    def bounds(*a, **k):
        calls["n"] += 1
        return (30000, 30000) if calls["n"] == 1 else (38000, 30000)

    monkeypatch.setattr(manager, "_canonical_bounds", bounds)
    token = _CANONICAL_LOOKUP.set(policy)
    try:
        manager._lookup_exact_cache(ids, extra_hash=7, max_prefix_tokens=BIG - 1)
    finally:
        _CANONICAL_LOOKUP.reset(token)
    assert calls["n"] == 2  # re-scanned after the wait
    assert seen.get("max_prefix_tokens") == 38000
    assert seen.get("min_prefix_tokens") == 37999


# ---- the mark machinery itself -------------------------------------------------------------


def _bare_disk():
    disk = object.__new__(apc_manager.SpillDiskStore)
    disk.__dict__["_handoff"] = (threading.Lock(), {})
    return disk


def test_marks_carry_token_lengths_and_fire_on_unmark():
    disk = _bare_disk()
    disk._mark_handoff(7, 1 << 30, 35000)
    disk._mark_handoff(8, 1 << 20, 20000)
    assert disk.handoff_outstanding_bytes() == (1 << 30) + (1 << 20)
    assert disk.handoff_marks_beyond(30000) == {7: (1 << 30, 35000)}
    # ``exact`` adds the demanded boundary's file even when it sits under the threshold
    assert disk.handoff_marks_beyond(30000, exact=20000) == {
        7: (1 << 30, 35000),
        8: (1 << 20, 20000),
    }
    assert disk.handoff_marks_beyond(35000, exact=20000) == {8: (1 << 20, 20000)}
    lock, marks = disk.__dict__["_handoff"]
    with lock:
        ev = marks[7][2]
    disk._unmark_finished([7])  # every completion path pops through here
    assert ev.is_set()
    assert disk.handoff_marks_beyond(0) == {8: (1 << 20, 20000)}
    waited_ms, pending = disk.wait_handoffs([7], timeout_s=0.01)
    assert pending == [] and waited_ms >= 0.0


def test_wait_handoffs_bounds_a_stuck_mark():
    disk = _bare_disk()
    disk._mark_handoff(7, 1 << 30, 35000)
    t0 = time.perf_counter()
    waited_ms, pending = disk.wait_handoffs([7], timeout_s=0.05)
    assert pending == [7]
    assert waited_ms >= 40 and (time.perf_counter() - t0) < 5.0


def test_wait_handoffs_returns_when_the_writer_finishes():
    disk = _bare_disk()
    disk._mark_handoff(7, 1 << 30, 35000)
    lock, marks = disk.__dict__["_handoff"]
    with lock:
        ev = marks[7][2]
    threading.Timer(0.02, lambda: disk._unmark_finished([7])).start()
    waited_ms, pending = disk.wait_handoffs([7], timeout_s=5.0)
    assert pending == [] and ev.is_set() and waited_ms < 5000.0


def test_wait_handoffs_ignores_hashes_that_are_not_marked():
    disk = _bare_disk()
    disk._mark_handoff(7, 1 << 30, 35000)
    waited_ms, pending = disk.wait_handoffs([8], timeout_s=0.01)  # 8 was never marked
    assert pending == [] and waited_ms >= 0.0
