"""The wider eviction lane uses half the tier only above the memory reserve."""

from __future__ import annotations

import threading

import pytest
from mlx_vlm.apc import _cache_nbytes, _sequence_hash

from tests.support.apc_manager_support import _cache
from tests.support.apc_write_behind_support import _disk_mgr
from yunshu_engine.apc_manager import SpillDiskStore, _Held


@pytest.mark.parametrize("above_reserve", (False, True))
def test_half_tier_handoffs_keep_the_reserve_and_exact_boundary(
    tmp_path, monkeypatch, above_reserve
):
    gate = threading.Event()
    real = SpillDiskStore._write_payload_impl

    def held(self, *args):
        assert gate.wait(20)
        return real(self, *args)

    monkeypatch.setattr(SpillDiskStore, "_write_payload_impl", held)
    m = _disk_mgr(tmp_path)
    m.disk.queue_max_bytes = 0
    n = 128
    size = _cache_nbytes(_cache(n))
    m.memory_max_bytes = 8 * size
    m.memory_reserve_bytes = 100
    monkeypatch.setattr(m, "_memory_headroom", lambda: 101 if above_reserve else 99)
    keys = []
    try:
        for c in range(5):
            ids = tuple(range(1000 * (c + 1), 1000 * (c + 1) + n))
            key = _sequence_hash(ids, 0, 16)
            keys.append(key)
            m._spill(key, _Held(ids, 0, _cache(n)))
        # Original lane admits two. Its extension admits two more only with
        # reserve room, including outstanding+size == half, but never a fifth.
        admitted = 4 if above_reserve else 2
        assert m.disk.handoff_outstanding_bytes() == admitted * size
        assert m.dropped_lost == 5 - admitted
        assert m.dropped_covered == 0
    finally:
        gate.set()
        m.disk.flush()
    for key in keys[:admitted]:
        assert m.disk.load_exact_cache(key, prefix_len=n) is not None
    for key in keys[admitted:]:
        assert m.disk.load_exact_cache(key, prefix_len=n) is None
    m.close()


def test_two_large_checkpoints_still_fit_when_half_tier_is_smaller(
    tmp_path, monkeypatch
):
    gate = threading.Event()
    real = SpillDiskStore._write_payload_impl

    def held(self, *args):
        assert gate.wait(20)
        return real(self, *args)

    monkeypatch.setattr(SpillDiskStore, "_write_payload_impl", held)
    m = _disk_mgr(tmp_path)
    m.disk.queue_max_bytes = 0
    size = _cache_nbytes(_cache(128))
    m.memory_max_bytes = size
    m.memory_reserve_bytes = 100
    monkeypatch.setattr(m, "_memory_headroom", lambda: 101)
    try:
        for c in range(2):
            ids = tuple(range(c * 1000, c * 1000 + 128))
            m._spill(_sequence_hash(ids, 0, 16), _Held(ids, 0, _cache(128)))
        assert m.disk.handoff_outstanding_bytes() == 2 * size
        assert m.dropped_lost == 0
    finally:
        gate.set()
        m.disk.flush()
        m.close()
