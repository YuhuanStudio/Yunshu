"""The SSD cache budget: one checkpoint write (note_written + enforce) does not walk every cached file."""

from collections import namedtuple

import pytest

from yunshu_engine.apc import disk_budget
from yunshu_engine.apc.disk_budget import DiskBudget, _Entry

_Usage = namedtuple("_Usage", "total used free")


class _Counting(_Entry):
    reads = 0

    def __getattribute__(self, name):
        if name in ("path", "size", "mtime", "ns"):
            _Counting.reads += 1
        return super().__getattribute__(name)


@pytest.mark.parametrize("n", [200, 800, 3200])
def test_write_and_eviction_cost_does_not_grow_with_files(tmp_path, monkeypatch, n):
    monkeypatch.setattr(disk_budget, "disk_usage", lambda p: _Usage(10**12, 0, 10**12))
    ns = tmp_path / "ns"
    seed = [_Counting(ns / f"f{i}.safetensors", 10, float(i), "ns") for i in range(n)]
    monkeypatch.setattr(disk_budget, "scan_root", lambda root: list(seed))
    budget = DiskBudget(tmp_path, cap_bytes=10 * n, reserve_pct=0, reserve_min_bytes=0)
    # first call scans (and may prune stale namespaces): not part of the per-write cost
    budget.enforce()
    _Counting.reads = 0
    writes = 40
    for k in range(writes):
        budget.note_written(ns / f"new{k}.safetensors", 10)
        budget.enforce()
    per_write = _Counting.reads / writes
    assert budget.used() == 10 * n  # each write evicted the oldest file
    assert not (
        budget._entries is not None and (ns / "f0.safetensors") in budget._entries
    )
    assert per_write <= 12  # old: about 6 * n entry reads per write
