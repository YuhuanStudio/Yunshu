"""Slots grows its pool geometrically once slots are large (cap > 4096): R joins one by one copy O(R) slots
in total, not 1 + 2 + .. + R (every resize pads each layer's whole buffer)."""

from __future__ import annotations

import pytest

pytest.importorskip("mlx.core")

from yunshu_engine.round_driver.batch import Slots  # noqa: E402


def joins(R: int, cap: int, per: int = 1 << 20):
    s = Slots(0)
    s.cap = cap
    s.slot_bytes = lambda: per  # a small slot: the byte cap does not bind
    copied = []
    # the buffers are empty: only the pool size matters
    s._resize = lambda S2, cap2: copied.append(S2)
    got = [s.alloc() for _ in range(R)]
    return s, got, copied


def test_pool_growth_copies_linear_slots():
    totals = []
    for R in (32, 128, 512):
        s, got, copied = joins(R, cap=32768)
        assert sorted(got) == list(range(R))  # every join got its own slot
        assert s.S >= R
        totals.append(sum(copied) / R)
    assert max(totals) <= 10, totals  # per-join slots copied: ~R/2 before, constant now


def test_released_slots_are_reused_without_growth():
    s, got, copied = joins(8, cap=32768)
    n = len(copied)
    for slot in got[:3]:
        s.release(slot)
    again = [s.alloc() for _ in range(3)]
    assert sorted(again) == sorted(got[:3])
    assert len(copied) == n


def test_idle_kv_of_a_growth_is_capped_by_bytes():
    from yunshu_engine.round_driver.batch import IDLE_GROWTH_BYTES

    # 256 MiB .. 8 GiB per slot (27B: 2 GiB at 32K, 8 GiB at 128K)
    for per in (1 << 28, 1 << 30, 2 << 30, 8 << 30):
        s, _, copied = joins(64, cap=131072, per=per)
        # after the last join the pool holds at most IDLE_GROWTH_BYTES of unused slots
        assert len(s.free) * per <= IDLE_GROWTH_BYTES, (per, len(s.free))
    s, _, copied = joins(8, cap=32768, per=2 << 30)
    # 2 GiB slots grow one at a time
    assert copied == list(range(1, 9)) or copied[-1] == 8


def test_dense_batch_returns_its_pool_when_the_last_row_leaves():
    from types import SimpleNamespace

    from yunshu_engine.round_driver.dense import DenseBatch

    b = object.__new__(DenseBatch)
    rows = [SimpleNamespace(n=1, slot=i, cache=None) for i in range(3)]
    b.rows, b._len = list(rows), {id(r): 1 for r in rows}
    b.layers, b.kv_format = [], "bf16"
    b.slots = Slots(0)
    b.slots.S, b.slots.cap = 8, 32768
    b.leave(rows[:2])
    assert b.slots.S == 8  # a row is still decoding: the pool stays
    b.leave(rows[2:])
    # idle batch holds no KV
    assert b.rows == [] and b.slots.S == 0 and b.slots.cap == 0
