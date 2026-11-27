"""DenseBatch ``commit_window`` / ``leave`` look rows up by id, not by scanning ``rows`` per row: the rows the batch
walks while committing every row of a step (and removing a whole group) stay linear in R, not R^2."""

from __future__ import annotations

import pytest

pytest.importorskip("mlx_lm")

from types import SimpleNamespace  # noqa: E402

from yunshu_engine.round_driver.dense import DenseBatch  # noqa: E402


class CountingRows(list):
    walked = 0

    def __iter__(self):
        for x in super().__iter__():
            type(self).walked += 1
            yield x

    def __contains__(self, item):
        return any(x == item for x in self)


class Slots:
    def __init__(self):
        self.released = []

    def release(self, slot):
        self.released.append(slot)


def batch(R):
    b = object.__new__(DenseBatch)
    rows = [SimpleNamespace(n=10, slot=i, cache=None) for i in range(R)]
    b.rows = CountingRows(rows)
    b._len = {id(r): 12 for r in rows}
    b._window = {id(r): 3 for r in rows}
    b._lens = [3] * R
    b.slots = Slots()
    b.layers = []
    b.kv_format = "bf16"
    return b, rows


def test_commit_window_walks_no_rows():
    counts = []
    for R in (16, 64, 256):
        b, rows = batch(R)
        CountingRows.walked = 0
        for r in rows:
            b.commit_window(r, [1, 2])
        counts.append(CountingRows.walked)
        assert all(r.n == 12 and b._len[id(r)] == 11 for r in rows)
    assert counts == [0, 0, 0]


def test_leave_walks_the_rows_a_constant_number_of_times():
    walked = []
    for R in (16, 64, 256):
        b, rows = batch(R)
        gone = rows[: R // 2]
        slots = [r.slot for r in gone]
        CountingRows.walked = 0
        # the empty-batch reset builds Slots; only a partial leave is measured
        b.leave(gone)
        walked.append(CountingRows.walked / R)
        assert len(b.rows) == R - len(gone)
        assert b.slots.released == slots
    assert max(walked) <= 3, walked
