"""A row that finishes while its queued step is settled keeps that window: the queued forward's input is the token
before the one just emitted, which a normal finish holds (review H53 T2)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from yunshu_engine.round_driver.driver import RoundDriver


class _Batch:
    def __init__(self, rows):
        self.rows = rows
        self.committed, self.dropped = [], 0

    def commit_window(self, row, path):
        self.committed.append(len(path))

    def end_window(self):
        pass

    def drop_open(self):
        self.dropped += 1


@pytest.mark.parametrize("finishing", [(True,), (True, True), (True, False)])
def test_the_window_is_committed_whoever_finishes(finishing) -> None:
    rows = [
        SimpleNamespace(ahead=mx.array([7]), ahead_extra=None, finished=False, ends=e)
        for e in finishing
    ]
    batch = _Batch(rows)
    released = []

    def emit(row, committed, extra, events):
        row.finished = row.ends

    driver = SimpleNamespace(
        rows=list(rows),
        batch=batch,
        _open=True,
        ahead_steps=0,
        steps=0,
        _emit=emit,
        _release=released.extend,
    )
    driver._close_open = lambda survivors: RoundDriver._close_open(driver, survivors)
    RoundDriver._settle_ahead(driver)
    assert batch.committed == [1] * len(rows) and batch.dropped == 0
    assert released == [r for r in rows if r.ends]
