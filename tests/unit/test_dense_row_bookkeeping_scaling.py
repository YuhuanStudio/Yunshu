"""Per-step bookkeeping of the dense batch does not scan the row list once per row (O(R) per row = O(R^2) per step)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")

from yunshu_engine.round_driver.dense import DenseBatch  # noqa: E402


class _Scans(list):
    """A row list that counts how many times it is walked (iteration or ``in`` / ``index``)."""

    scans = 0

    def __iter__(self):
        type(self).scans += 1
        return super().__iter__()

    def __contains__(self, item):
        type(self).scans += 1
        return super().__contains__(item)

    def index(self, *args):
        type(self).scans += 1
        return super().index(*args)


def _batch(n: int) -> DenseBatch:
    b = object.__new__(DenseBatch)
    rows = [SimpleNamespace(slot=i, n=5, cache=None) for i in range(n)]
    b.rows = _Scans(rows)
    b._len = {id(r): 5 for r in rows}
    b._window = {id(r): 2 for r in rows}
    b.slots = SimpleNamespace(release=lambda slot: None)
    b.layers = []
    b.kv_format = "bf16"
    return b


@pytest.mark.parametrize("n", [8, 256])
def test_commit_window_does_not_walk_the_row_list(n):
    b = _batch(n)
    rows = list(b.rows)
    _Scans.scans = 0
    for r in rows:
        b.commit_window(r, [0])
    assert _Scans.scans == 0
    assert all(b._len[id(r)] == 5 - 1 for r in b.rows)


@pytest.mark.parametrize("n", [8, 256])
def test_leave_walks_the_row_list_a_constant_number_of_times(n):
    b = _batch(n)
    gone = list(b.rows)[: n - 1]
    _Scans.scans = 0
    b.leave(gone)
    assert _Scans.scans <= 2, "leave scanned the row list per gone row"
    assert len(b.rows) == 1
