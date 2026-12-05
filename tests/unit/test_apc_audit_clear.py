"""A cleared tier stays cleared: no queued write-behind lands afterwards, and clear() resets the bookkeeping of the entries it dropped (APC audit #2, #6)."""

import threading

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.apc_write_behind_support import _cache, _disk_mgr, _files, _ids  # noqa: E402


def test_clear_ssd_does_not_let_a_queued_write_come_back(tmp_path):
    m = _disk_mgr(tmp_path, persist_on_store=True)
    gate = threading.Event()
    real = m.disk._write_payload_impl

    def slow(*args, **kwargs):
        gate.wait(5)
        return real(*args, **kwargs)

    m.disk._write_payload_impl = slow
    m.begin_request()
    assert m.store_exact_cache(_ids(2000), _cache(96))
    # the writer is still holding the payload when the console clears
    threading.Timer(0.3, gate.set).start()
    m.clear_tier("ssd")
    m.disk.flush()
    assert _files(tmp_path) == []


def test_clear_resets_the_persistence_and_plan_bookkeeping(tmp_path):
    m = _disk_mgr(tmp_path)
    m._unpersisted[1] = None
    m._expired_boundaries.add(3)
    m._span_plans[2] = (4,)
    m.clear()
    assert not m._unpersisted and not m._expired_boundaries and not m._span_plans


def test_a_vetoed_restore_does_not_count_as_a_hit(tmp_path):
    from yunshu_engine.apc_manager import _sequence_hash

    m = _disk_mgr(tmp_path)
    ids = _ids(3000)
    m.begin_request()
    assert m.store_exact_cache(ids, _cache(96))
    m._expired_boundaries.add(_sequence_hash(tuple(ids), 0, m.block_size))
    cache, n = m.lookup_exact_cache(ids + [1, 2, 3], extra_hash=0)
    assert n == 0 or n < len(ids)
    assert m.stats.hits == 0 and m.stats.matched_tokens == 0


def test_retracting_a_standing_hit_leaves_an_unrelated_lookup_record_alone(tmp_path):
    from yunshu_engine.apc_manager import Lookup

    m = _disk_mgr(tmp_path)
    other = Lookup(10, 5, "ram", 1.0, 0.0, None)
    m.lookups.append(other)
    m.tier_hits["ram"] += 1
    m.stats.hits += 1
    m.stats.matched_tokens += 5
    m._hit_undo.append(
        {
            "n": 5,
            "deltas": {"hits": 1, "matched_tokens": 5},
            "ekey": None,
            "eprior": None,
            "standing": True,
        }
    )
    m.retract_lookup(5)
    assert other in m.lookups and m.tier_hits["ram"] == 1
    assert m.stats.hits == 0 and m.stats.matched_tokens == 0


def test_a_written_checkpoint_is_synced_before_the_write_counts(tmp_path, monkeypatch):
    import os

    synced = []
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(fd), real(fd))[1])
    m = _disk_mgr(tmp_path, persist_on_store=True)
    m.begin_request()
    assert m.store_exact_cache(_ids(2000), _cache(96))
    m.disk.flush()
    assert len(synced) >= 2  # the file and its directory
