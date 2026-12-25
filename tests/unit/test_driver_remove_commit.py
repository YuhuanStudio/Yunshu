"""A cancelled prefill commits what it forwarded (SPEC-46 L075, upstream mlx-serve 385c3957 /
218c7664): ``RoundDriver.remove`` flushes the row's deferred captures before the release frees
their cache state, so a retry of the same prompt resumes from the last forwarded boundary instead
of re-prefilling. On main the captures are discarded and the retry starts cold.
"""

from __future__ import annotations

from yunshu_engine.round_driver.driver import RoundDriver
from yunshu_engine.round_driver.recovery import Recovery


class _FakeAPC:
    def __init__(self) -> None:
        self.flushed = 0
        self.discarded = 0

    def flush_deferred_checkpoints(self) -> None:
        self.flushed += 1

    def discard_deferred_checkpoints(self) -> None:
        self.discarded += 1


class _BadAPC(_FakeAPC):
    def flush_deferred_checkpoints(self) -> None:
        self.flushed += 1  # the attempt counts; the publish fails
        raise RuntimeError("flush failed")


class _FakeReq:
    def __init__(self, handle: object) -> None:
        self.handle = handle


class _FakeRow:
    def __init__(self, handle: object, apc: object) -> None:
        self.req = _FakeReq(handle)
        self.apc = apc


def _driver_with(rows: list, deferred: list) -> RoundDriver:
    drv = RoundDriver.__new__(RoundDriver)
    drv.rows = rows
    drv._deferred_apcs = deferred
    drv._pending_join = []
    drv.recovery = Recovery(drv)
    drv.dflash = None
    drv._drop_ahead = lambda gone: None
    drv._release = lambda gone: None
    return drv


def test_a_removed_row_commits_its_forwarded_captures_before_the_release():
    apc = _FakeAPC()
    handle = object()
    drv = _driver_with([_FakeRow(handle, apc)], [apc])
    RoundDriver.remove(drv, handle)
    assert apc.flushed == 1  # committed what the completed spans forwarded
    assert apc.discarded == 1  # the list is cleared either way (a no-op after a flush)
    assert drv._deferred_apcs == []
    assert drv.rows == []


def test_a_row_without_deferred_captures_is_removed_quietly():
    handle = object()
    drv = _driver_with([_FakeRow(handle, None)], [])
    RoundDriver.remove(drv, handle)
    assert drv.rows == []


def test_a_failed_flush_still_drops_the_captures_and_leaves_the_row():
    apc = _BadAPC()
    handle = object()
    drv = _driver_with([_FakeRow(handle, apc)], [apc])
    RoundDriver.remove(drv, handle)  # _flush_pending guards per apc
    assert apc.flushed == 1
    assert apc.discarded == 1  # the fallback drops the captures
    assert drv._deferred_apcs == []
    assert drv.rows == []
