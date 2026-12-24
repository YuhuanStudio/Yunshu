"""A decode step that fails leaves no open window behind (R3-FORWARD F2): a window holds its row's whole cache."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("mlx_vlm")

from yunshu_engine.arch.qwen4.flashnext import FlashNextBatch  # noqa: E402
from yunshu_engine.arch.qwen35.dflash import DFlashBatch  # noqa: E402
from yunshu_engine.round_driver.generic import GenericBatch  # noqa: E402


def _rows(n):
    return [SimpleNamespace(slot=1, n=4) for _ in range(n)]


def test_a_leaving_flashnext_row_takes_its_transaction():
    batch = object.__new__(FlashNextBatch)
    a, b = _rows(2)
    aborted: list[str] = []
    batch.rows = [a, b]
    for row, name in ((a, "ta"), (b, "tb")):
        batch.hold(row, SimpleNamespace(abort=lambda name=name: aborted.append(name)))
    batch.leave([a])
    assert batch.rows == [b] and aborted == ["ta"] and list(batch.windows) == [id(b)]
    batch.leave([b])
    assert aborted == ["ta", "tb"] and not batch.windows


def test_an_abort_before_anything_opened_keeps_the_real_error():
    batch = object.__new__(FlashNextBatch)
    batch.rows = _rows(1)
    batch.abort()  # was: AssertionError in place of the forward's error


def test_a_leaving_generic_row_leaves_no_window_behind():
    batch = object.__new__(GenericBatch)
    a, b = _rows(2)
    batch.rows = [a, b]
    batch.hold(a, (3, "cache of a"))
    batch.hold(b, (1, None))
    batch.leave([a])
    assert batch.windows == {id(b): (1, None)}


def test_a_leaving_dflash_row_leaves_no_held_window():
    batch = object.__new__(DFlashBatch)
    a, b = _rows(2)
    batch.rows, batch.copy_rows = [a, b], None
    batch.prof = SimpleNamespace(finish=lambda key: None)
    for name in (
        "rings",
        "hidden",
        "tails",
        "walk_rows",
        "prebuilt",
        "budgets",
        "stats",
    ):
        setattr(batch, name, {})
    for row in (a, b):
        batch.hold(row, ("result", None))
    batch.leave([a])
    assert list(batch.windows) == [id(b)]


def test_the_failure_handler_aborts_the_windows_before_the_rows_go():
    import threading

    from yunshu_engine.batch_runner import BatchRunner

    order = []
    runner = object.__new__(BatchRunner)
    runner._lock = threading.Lock()
    runner._pending, runner._driving = [], True
    job = SimpleNamespace(driver=None)
    runner._driver_jobs = {1: job}
    runner.driver = SimpleNamespace(
        batch=SimpleNamespace(abort=lambda: order.append("abort")),
        remove=lambda job, failed=False: order.append("remove"),
    )
    runner._emit = lambda job, exc: None
    runner._stopped = lambda j: False

    def boom():
        raise ValueError("step failed")

    runner.inflight = boom
    runner._drained = lambda: None
    runner._schedule = lambda: None
    runner._decode_pending = ("group", "job", [], None)
    runner._drive_slice_body(True)
    assert order == ["abort", "remove"]
    # a reply kept for later is dropped with the failed step
    assert runner.__dict__.get("_decode_pending") is None


# -- window undo is exact (R3-FORWARD F3): a row that survives a failed step holds ``row.n`` positions again


class _Kv:
    def __init__(self, offset, trimmable=True):
        self.offset, self.trimmable = offset, trimmable

    def is_trimmable(self):
        return self.trimmable

    def trim(self, n):
        self.offset -= n


def test_a_generic_abort_trims_what_the_failed_window_appended():
    batch = object.__new__(GenericBatch)
    # one layer had appended the 3-position window when the forward raised, the other had not
    row = SimpleNamespace(n=4, cache=[_Kv(7), _Kv(4)], broken=False)
    batch.hold(row, (3, None))
    batch.abort_window(row)
    assert [c.offset for c in row.cache] == [4, 4] and not row.broken


def test_a_generic_abort_marks_a_row_it_cannot_restore():
    batch = object.__new__(GenericBatch)
    row = SimpleNamespace(n=4, cache=[_Kv(5, trimmable=False)], broken=False)
    batch.hold(row, (1, None))
    batch.abort_window(row)
    assert row.broken


def test_a_dense_abort_forgets_the_failed_window():
    from yunshu_engine.round_driver.dense import DenseBatch

    batch = object.__new__(DenseBatch)
    row = SimpleNamespace(n=4)
    batch._len = {id(row): 7}
    batch.hold(row, 3)  # as forward holds the window whose positions it counted
    batch.abort_window(row)
    assert batch._len[id(row)] == 4


# -- a crashed slice leaves no restore ticket behind (review H46 M3)


def test_a_failed_slice_releases_its_pending_tickets_and_only_a_live_one_is_work():
    import threading

    from yunshu_engine.batch_runner import BatchRunner
    from yunshu_engine.memory_ledger import MemoryLedger

    released = []
    ticket = SimpleNamespace(ended=False, release=lambda: released.append(1))
    runner = object.__new__(BatchRunner)
    runner.ledger = MemoryLedger()
    runner.register_committed_source("llm:a")
    runner._lock = threading.Lock()
    runner._driver_jobs, runner._driving, runner.driver = {}, True, None
    job = SimpleNamespace()
    job._restore_ticket = ticket
    runner._pending, runner._restore_tickets = [job], [ticket]
    runner._emit = lambda job, exc: None
    assert runner.ledger.working(exclude="llm:b")
    ticket.ended = True  # done or released, still in the list
    assert not runner.ledger.working(exclude="llm:b")
    ticket.ended = False
    runner._fail_all(RuntimeError("slice crashed"))
    assert released == [1] and not runner.__dict__.get("_restore_tickets")
    assert not runner.ledger.working(exclude="llm:b")
