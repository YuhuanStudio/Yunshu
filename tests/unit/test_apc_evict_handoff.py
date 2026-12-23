"""RSI-T3 item 0: an evicted entry that does not fit the write-behind queue is handed to the
SSD writer instead of written inline by the evicting (request) thread.

Production shape (12-09, 378 "[make room X ms, of it evicted entries written inline Y ms]"
events): deep-context checkpoints are several GiB, the queue bound is 1 GiB, so an evicted
checkpoint that the queue cannot take was written inline before its store's reply ended
(1.1-5.8 s). The handoff queues it under a thread-local bound raise covering pending+size,
while outstanding + size stays within the entry-scaled handoff bound (min(tier//2,
max(tier//4, 2*size) -- the Claude lead's decision 2026-12-10: the old flat tier//4 held at
most ONE deep handoff at the 32 GiB production tier, so a second concurrent deep eviction
always overflowed), or when the lane is FREE (outstanding == 0, the single-entry escape:
production deep entries reach 8.7 GiB, and a single handoff is RAM-neutral vs the inline
write). Past the bound the entry is DROPped instead of written inline -- the request thread
never writes a multi-GiB file (the 3.3-28 s stall class); an evicted deep entry is an older
prefix of a linear conversation and the newer, longer checkpoint covers its reuse. Drops are
counted as dropped_unpersisted. Make-room subtracts the outstanding bytes from the headroom
so the RAM bound is not exceeded. A handoff whose entry file is ALREADY on disk is skipped
entirely (the mark-leak pre-check: _enqueue_shard's exists-dedup returns True without
enqueueing, so _finish_write never fires and the mark would stick forever -- the production
leak that disabled the fix from 20:11:06); a write_now-False (empty payload) clears its mark
immediately.
"""

from __future__ import annotations

import threading
import time

import mlx.core as mx
import pytest

from yunshu_engine.apc_manager import (
    SpillDiskStore,
    YunshuAPCManager,
    _Held,
)

QUEUE_MAX = 1 << 20  # 1 MiB queue bound
BLOCK = 16


def _cache(n=32, heads=2, dim=4):
    from mlx_vlm.models.cache import ArraysCache, KVCache

    kv = KVCache()
    kv.keys = mx.ones((1, heads, n, dim), dtype=mx.bfloat16)
    kv.values = mx.ones((1, heads, n, dim), dtype=mx.bfloat16) * 2
    kv.offset = n
    ac = ArraysCache(2)
    ac.cache = [mx.ones((1, 3, 4), dtype=mx.bfloat16), mx.ones((1, 2, 2, 2))]
    return [ac, kv]


def _tokens(n):
    return tuple(range(1, n + 1))


def _key(tokens):
    from mlx_vlm.apc import _sequence_hash

    return _sequence_hash(tokens, 0, BLOCK)


def _manager(tmp_path, ns):
    disk = SpillDiskStore(tmp_path, namespace=ns, num_workers=1, max_bytes=1 << 30)
    disk.queue_max_bytes = QUEUE_MAX
    mgr = YunshuAPCManager(
        num_blocks=64,
        block_size=BLOCK,
        disk=disk,
        overrides={"memory_max_gb": 1},
    )
    return mgr, disk


def _big(n=4096, heads=8, dim=128):
    # 2 x (1*8*4096*128*2B) = 16 MiB of KV: far over the 1 MiB queue bound.
    return _cache(n, heads, dim)


@pytest.fixture()
def gated_writer(monkeypatch):
    """The single writer thread blocks on a gate inside _write_payload_impl; every write is
    recorded with its thread name. An INLINE write (the calling/request thread) is not gated --
    it completes, which is what the lane-busy fallback asserts. Returns (gate, calls)."""
    gate = threading.Event()
    calls: list[tuple[str, str]] = []
    real = SpillDiskStore._write_payload_impl

    def impl(self, shard_id, block_hashes, payload):
        calls.append((shard_id, threading.current_thread().name))
        if threading.current_thread().name.startswith("apc-disk-"):
            assert gate.wait(10), "test never opened the writer gate"
        return real(self, shard_id, block_hashes, payload)

    monkeypatch.setattr(SpillDiskStore, "_write_payload_impl", impl)
    return gate, calls


def test_oversized_spill_is_handed_to_the_writer(tmp_path, gated_writer):
    gate, calls = gated_writer
    mgr, disk = _manager(tmp_path, "handoff")
    small = _key(_tokens(32))
    assert disk.write_now(small, _tokens(32), 0, _cache(32), synchronous=False)
    time.sleep(
        0.2
    )  # the writer took the small item and is blocked on the gate: pending > 0
    assert disk.pending_bytes > 0

    big_tokens = _tokens(4096)
    big = _key(big_tokens)
    held = _Held(big_tokens, 0, _big())
    t0 = time.perf_counter()
    mgr._spill(big, held)
    spill_ms = (time.perf_counter() - t0) * 1e3

    # handed off: fast return, the mark is outstanding, the queue carries the bytes,
    # nothing was written inline (no file yet, the writer is still gated)
    assert spill_ms < 100, f"_spill blocked ({spill_ms:.1f} ms) -- inline write?"
    assert disk.handoff_outstanding_bytes() > 0
    assert (
        disk._handoff[1][big][0] == disk.handoff_outstanding_bytes()
    )  # (size, n_tokens, event)
    assert big not in disk._exact_index  # not on disk yet
    assert all(t != "MainThread" for _, t in calls), calls

    # the writer finishes it: the mark clears and the entry lands (cache hit survives)
    gate.set()
    disk.flush()
    assert disk.handoff_outstanding_bytes() == 0
    assert big in disk._exact_index
    tokens, extra, cache = disk.load_exact_cache(big, prefix_len=len(big_tokens))
    assert tokens == big_tokens and extra == 0 and len(cache) == 2
    mgr.close()


def test_second_spill_within_bound_also_hands_off(tmp_path, gated_writer):
    """The production burst: two agents' giants evicted back to back, the writer still behind
    on the first -- the second is handed off too while outstanding + size fits the bound."""
    gate, calls = gated_writer
    mgr, disk = _manager(tmp_path, "twobound")  # tier 1 GiB -> bound 256 MiB
    small = _key(_tokens(32))
    assert disk.write_now(small, _tokens(32), 0, _cache(32), synchronous=False)
    time.sleep(0.2)  # writer gated on the small item: the queue is busy, pending > 0

    from mlx_vlm.apc import _cache_nbytes

    first_cache, second_cache = _big(), _big(4095)
    first, second = _key(_tokens(4096)), _key(_tokens(4095))
    size1 = _cache_nbytes(first_cache)
    mgr._spill(first, _Held(_tokens(4096), 0, first_cache))
    assert disk.handoff_outstanding_bytes() == size1
    calls.clear()
    mgr._spill(second, _Held(_tokens(4095), 0, second_cache))
    # 16 + 16 MiB <= the 256 MiB bound: handed off, NOT inline
    assert disk.handoff_outstanding_bytes() == size1 + _cache_nbytes(second_cache)
    assert all(t != "MainThread" for _, t in calls), calls
    gate.set()
    disk.flush()
    assert disk.handoff_outstanding_bytes() == 0
    for tokens, key in ((_tokens(4096), first), (_tokens(4095), second)):
        assert key in disk._exact_index
        got_tokens, _extra, got = disk.load_exact_cache(key, prefix_len=len(tokens))
        assert got_tokens == tokens
    mgr.close()


def test_spill_beyond_bound_is_dropped_not_written(tmp_path, gated_writer, monkeypatch):
    """Past the handoff bound the evicted entry is DROPPED (Claude lead's decision
    2026-12-10): no inline write on the request thread -- that was the 3.3-28 s stall class
    -- no mark, the lane stays as it was, nothing is enqueued, and the drop is counted
    (dropped_unpersisted, also in snapshot()). An evicted deep entry is an older prefix of a
    linear conversation; the newer, longer checkpoint covers its reuse."""
    gate, calls = gated_writer
    mgr, disk = _manager(tmp_path, "overbound")
    small = _key(_tokens(32))
    assert disk.write_now(small, _tokens(32), 0, _cache(32), synchronous=False)
    time.sleep(0.2)

    from mlx_vlm.apc import _cache_nbytes

    first_cache = _big()
    size1 = _cache_nbytes(first_cache)
    monkeypatch.setattr(mgr, "_handoff_bound_bytes", lambda size=0: size1)
    first, second = _key(_tokens(4096)), _key(_tokens(4000))
    mgr._spill(first, _Held(_tokens(4096), 0, first_cache))
    assert disk.handoff_outstanding_bytes() == size1  # 0 + size1 <= bound: handed off
    # a cache that cannot be cut back is covered once a longer prefix of the same chain stays: here one of 4095
    mgr._exact_cache[_key(_tokens(4095))] = _Held(_tokens(4095), 0, _cache(32))

    calls.clear()
    pending_before = int(disk.pending_bytes)
    t0 = time.perf_counter()
    mgr._spill(second, _Held(_tokens(4000), 0, _big(4000)))
    drop_ms = (time.perf_counter() - t0) * 1e3
    # the bound is reached: the second spill is DROPPED -- nothing ran on the request
    # thread, nothing was enqueued, the lane is unchanged, and the drop is counted
    assert all(t != "MainThread" for _, t in calls), calls
    assert drop_ms < 100, f"_spill blocked ({drop_ms:.1f} ms) -- a write?"
    assert int(disk.pending_bytes) == pending_before  # nothing enqueued
    assert (
        disk.handoff_outstanding_bytes() == size1
    )  # lane unchanged: a drop marks nothing
    assert mgr.dropped_unpersisted == 1
    assert mgr.snapshot()["dropped_unpersisted"] == 1
    gate.set()
    disk.flush()
    assert disk.handoff_outstanding_bytes() == 0
    assert first in disk._exact_index  # the handed-off entry landed
    assert second not in disk._exact_index  # the dropped entry never persisted
    assert not disk._shard_path(disk._exact_id_for(second)).exists()
    mgr._exact_cache.clear()
    mgr.close()


def test_single_entry_beyond_bound_still_hands_off(tmp_path, gated_writer, monkeypatch):
    """Lead's pre-review finding: production deep entries reach 8.7 GiB -- over the tier/4
    bound at any realistic tier. With the lane free (outstanding == 0) a single handoff is
    RAM-neutral vs the inline write, so the escape hands it off; the v1 lane of one did, and
    rejecting it would be a regression (the 8333-8891 MiB handoffs since the 19:57:58 restart
    are the proof those sizes occur in production)."""
    gate, calls = gated_writer
    mgr, disk = _manager(tmp_path, "bigsingle")  # tier 1 GiB -> bound 256 MiB
    small = _key(_tokens(32))
    assert disk.write_now(small, _tokens(32), 0, _cache(32), synchronous=False)
    time.sleep(0.2)

    from mlx_vlm.apc import _cache_nbytes

    giant_cache = _big()
    size = _cache_nbytes(giant_cache)
    monkeypatch.setattr(
        mgr, "_handoff_bound_bytes", lambda size=0: size // 4
    )  # bound < the entry
    key = _key(_tokens(4096))
    mgr._spill(key, _Held(_tokens(4096), 0, giant_cache))
    # lane free: the escape fires even though size > bound
    assert disk.handoff_outstanding_bytes() == size
    assert all(t != "MainThread" for _, t in calls), calls
    gate.set()
    disk.flush()
    assert disk.handoff_outstanding_bytes() == 0
    assert key in disk._exact_index
    mgr.close()


def test_existing_file_skips_handoff_no_mark(tmp_path, gated_writer):
    """The production mark leak (it disabled the handoff fix from 20:11:06): evicting an entry
    whose file is ALREADY on disk must not set a mark -- _enqueue_shard's path.exists() dedup
    returns True without enqueueing, so _finish_write never fires and the mark would stick
    forever (lane permanently busy -> every later oversize eviction inlines and the
    outstanding==0 escape never fires again). The pre-check skips handoff AND the write:
    outstanding stays 0, nothing is enqueued, nothing runs inline."""
    gate, calls = gated_writer
    mgr, disk = _manager(tmp_path, "leakfix")
    tokens = _tokens(4096)
    key = _key(tokens)
    cache = _big()
    # persist first: the file lands on disk (synchronous -> the calling thread, not gated)
    assert disk.write_now(key, tokens, 0, cache, synchronous=True)
    assert disk._shard_path(disk._exact_id_for(key)).exists()
    # busy queue: a small gated write holds pending > 0, so room < the giant's size
    small = _key(_tokens(32))
    assert disk.write_now(small, _tokens(32), 0, _cache(32), synchronous=False)
    time.sleep(0.2)
    pending_before = int(disk.pending_bytes)
    calls.clear()
    # handoff-eligible (size > room, lane free) -- but the file exists: skip entirely
    mgr._spill(key, _Held(tokens, 0, cache))
    assert disk.handoff_outstanding_bytes() == 0  # no mark: the leak cannot start
    assert int(disk.pending_bytes) == pending_before  # nothing enqueued
    assert all(t != "MainThread" for _, t in calls), calls  # nothing inline either
    gate.set()
    disk.flush()
    mgr.close()


def test_false_write_clears_the_mark(tmp_path, gated_writer):
    """Belt-and-suspenders: save_exact_cache returns False on an empty payload (nothing
    enqueued, _finish_write never fires) -- the mark must be cleared immediately or it sticks
    exactly like the exists-dedup leak."""
    gate, calls = gated_writer
    mgr, disk = _manager(tmp_path, "falsewrite")
    small = _key(_tokens(32))
    assert disk.write_now(small, _tokens(32), 0, _cache(32), synchronous=False)
    time.sleep(0.2)
    pending_before = int(disk.pending_bytes)
    calls.clear()
    # empty token_ids: handoff-eligible (size > room) but save_exact_cache's empty-payload
    # guard returns False without enqueueing
    key = _key(_tokens(4096))
    mgr._spill(key, _Held((), 0, _big()))
    assert disk.handoff_outstanding_bytes() == 0  # the False guard cleared the mark
    assert int(disk.pending_bytes) == pending_before  # nothing enqueued
    assert all(t != "MainThread" for _, t in calls), calls
    gate.set()
    disk.flush()
    mgr.close()


def test_handoff_bound_scales_with_size_capped_at_half_tier(tmp_path):
    """min(tier//2, max(tier//4, 2*size)) (decision 2026-12-10): small entries keep the old
    tier//4 bound (the default, size=0), a deep entry scales it so two same-size handoffs
    fit, and the cap holds the pile-up at tier//2."""
    disk = SpillDiskStore(tmp_path, namespace="bound", num_workers=1, max_bytes=1 << 30)
    mgr = YunshuAPCManager(
        num_blocks=64,
        block_size=BLOCK,
        disk=disk,
        overrides={"memory_max_gb": 4},
    )
    tier = 4 << 30
    assert mgr._handoff_bound_bytes() == tier // 4  # default: the old flat bound
    assert (
        mgr._handoff_bound_bytes(64 << 20) == tier // 4
    )  # 2*64 MiB < tier//4: the floor
    assert mgr._handoff_bound_bytes(800 << 20) == 1600 << 20  # 2*800 MiB: scales
    assert (
        mgr._handoff_bound_bytes(1200 << 20) == tier // 2
    )  # 2*1200 MiB > tier//2: the cap
    disk.close()


def test_two_deep_handoffs_fit_under_the_scaled_bound(tmp_path, gated_writer):
    """The production burst with the REAL formula (tier 1 GiB, no monkeypatch): two EQUAL-size
    deep evictions (~160 MiB, the two-agents'-giants shape) back to back while the writer is
    behind on the first. The old flat tier//4 bound (256 MiB) fit at most one -- outstanding
    160 + 160 = 320 > 256 would overflow (and used to inline, the 3.3-28 s class); 2*size
    scales the bound to 320 MiB, so the second handoff fits exactly (2S <= 2S) and nothing is
    dropped. Note the bound scales with the entry being evicted: a second entry SMALLER than
    the outstanding one has bound 2*size2 < outstanding + size2 and drops -- the safe cheap
    outcome the decision chose (the newer checkpoint covers reuse)."""
    gate, calls = gated_writer
    mgr, disk = _manager(
        tmp_path, "twodeep"
    )  # tier 1 GiB -> floor 256 MiB, cap 512 MiB
    small = _key(_tokens(32))
    assert disk.write_now(small, _tokens(32), 0, _cache(32), synchronous=False)
    time.sleep(0.2)  # writer gated on the small item: the queue is busy

    from mlx_vlm.apc import _cache_nbytes

    first_tokens = _tokens(40960)
    second_tokens = tuple(
        range(1 << 20, (1 << 20) + 40960)
    )  # same length, different key
    first_cache, second_cache = _cache(40960, 8, 128), _cache(40960, 8, 128)
    size = _cache_nbytes(first_cache)
    assert size == _cache_nbytes(second_cache)
    assert 2 * size > 256 << 20  # over the tier//4 floor: the scaling must engage
    assert mgr._handoff_bound_bytes(size) == 2 * size  # min(512, max(256, 2*size))
    first, second = _key(first_tokens), _key(second_tokens)
    mgr._spill(first, _Held(first_tokens, 0, first_cache))
    assert disk.handoff_outstanding_bytes() == size  # lane free: the escape hands off
    calls.clear()
    mgr._spill(second, _Held(second_tokens, 0, second_cache))
    # outstanding + size = 2*size <= bound: the second deep handoff fits, NOT dropped
    assert disk.handoff_outstanding_bytes() == 2 * size
    assert mgr.dropped_unpersisted == 0
    assert all(t != "MainThread" for _, t in calls), calls
    gate.set()
    disk.flush()
    assert disk.handoff_outstanding_bytes() == 0
    for tokens, key in ((first_tokens, first), (second_tokens, second)):
        assert key in disk._exact_index
        got_tokens, _extra, got = disk.load_exact_cache(key, prefix_len=len(tokens))
        assert got_tokens == tokens
    mgr.close()


def test_entry_that_fits_is_queued_not_handed(tmp_path, gated_writer):
    gate, calls = gated_writer
    mgr, disk = _manager(tmp_path, "fits")
    small = _key(_tokens(32))
    assert disk.write_now(small, _tokens(32), 0, _cache(32), synchronous=False)
    time.sleep(0.2)

    mid_tokens = _tokens(3200)  # ~100 KiB: fits the remaining queue room
    mid = _key(mid_tokens)
    mgr._spill(mid, _Held(mid_tokens, 0, _cache(3200)))
    assert disk.handoff_outstanding_bytes() == 0  # no handoff: it fit the queue
    assert mgr.dropped_unpersisted == 0  # regression guard: enqueue never drops
    gate.set()
    disk.flush()
    assert mid in disk._exact_index
    mgr.close()


def test_an_outstanding_handoff_is_not_taken_off_the_headroom(tmp_path, monkeypatch):
    from mlx_vlm.apc import APCManager

    monkeypatch.setattr(APCManager, "_memory_headroom", lambda self: 1 << 30)
    mgr, disk = _manager(tmp_path, "headroom")
    assert mgr._memory_headroom() == 1 << 30
    # the writer's arrays are active memory, which the reading has already
    disk._mark_handoff(1234, 5 << 20)
    assert mgr._memory_headroom() == 1 << 30
    disk._unmark_finished([1234])
    assert mgr._memory_headroom() == 1 << 30
    mgr.close()


def test_failed_write_clears_the_mark(tmp_path, monkeypatch):
    """A handoff the writer cannot land must not leak its mark (the lane would stay busy
    forever and every later oversize spill would fall back to inline)."""
    gate = threading.Event()

    def impl(self, shard_id, block_hashes, payload):
        assert gate.wait(10)
        return False  # the write failed

    monkeypatch.setattr(SpillDiskStore, "_write_payload_impl", impl)
    mgr, disk = _manager(tmp_path, "failed")
    big_tokens = _tokens(4096)
    mgr._spill(_key(big_tokens), _Held(big_tokens, 0, _big()))
    assert disk.handoff_outstanding_bytes() > 0
    gate.set()
    disk.flush()
    assert (
        disk.handoff_outstanding_bytes() == 0
    )  # cleared by _finish_write despite the failure
    # the lane is free again: the next oversize spill hands off instead of inline-writing
    second = _tokens(4095)
    mgr._spill(_key(second), _Held(second, 0, _big(4095)))
    assert disk.handoff_outstanding_bytes() > 0
    gate.set()
    disk.flush()
    mgr.close()


def _restore_room(mgr, once):
    import yunshu_engine.apc_manager as am

    token = am._DISK_RESTORE.set([None])
    try:
        return mgr._make_room(2 * once)
    finally:
        am._DISK_RESTORE.reset(token)


def test_make_room_counts_writer_bytes_once_with_an_anchor(tmp_path, monkeypatch):
    """R3-STORAGE S1 (production 12-16..12-22, 32 of 33 refusals): 40 MiB really free, 19 needed."""
    from mlx_vlm.apc import APCManager

    monkeypatch.setattr(APCManager, "_memory_headroom", lambda self: 100 << 20)
    mgr, disk = _manager(tmp_path, "once")
    mgr.memory_reserve_bytes = 10 << 20
    mgr._anchors = {1: 1}
    disk._mark_handoff(7, 60 << 20)
    assert _restore_room(mgr, 8 << 20)
    disk._unmark_finished([7])
    mgr._anchors = {}
    mgr.close()


def test_make_room_sees_what_it_evicted_with_an_anchor(tmp_path, monkeypatch):
    from mlx_vlm.apc import APCManager

    monkeypatch.setattr(
        APCManager,
        "_memory_headroom",
        lambda self: (30 << 20) - self._resident_bytes_locked(),
    )
    mgr, _disk = _manager(tmp_path, "evict")
    mgr._exact_cache.spill = (
        None  # an entry already on the SSD: eviction frees it at once
    )
    toks = _tokens(4096)
    mgr._exact_cache[_key(toks)] = _Held(toks, 0, _big())  # 16 MiB, evictable
    mgr.memory_reserve_bytes = 10 << 20
    mgr._anchors = {1: 1}
    assert _restore_room(mgr, 8 << 20)  # 30 MiB free after the eviction, 19 needed
    mgr._anchors = {}
    mgr.close()


def test_make_room_counts_the_entry_it_evicts_behind_a_protected_front(
    tmp_path, monkeypatch
):
    """R3-STORAGE S6: a protected 16 MiB tip in front of a small entry; evicting the small one must not count as 16 MiB."""
    from mlx_vlm.apc import APCManager

    monkeypatch.setattr(
        APCManager,
        "_memory_headroom",
        lambda self: (30 << 20) - self._resident_bytes_locked(),
    )
    mgr, _disk = _manager(tmp_path, "front")
    mgr._exact_cache.spill = None
    tip, small = _tokens(4096), tuple(range(1, 65))
    mgr._exact_cache[_key(tip)] = _Held(tip, 0, _big())
    mgr._exact_cache[_key(small)] = _Held(small, 0, _cache(64))
    mgr._exact_cache.protect = lambda key: key == _key(tip)
    mgr.memory_reserve_bytes = 10 << 20
    # the small entry goes first and does not free enough, so the tip goes too; counting the tip for the small one
    # stopped the loop after it and refused a restore that had room
    assert _restore_room(mgr, 8 << 20)
    assert not mgr._exact_cache
    mgr.close()
