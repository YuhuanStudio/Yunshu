"""Shared helpers of test_vlm_runner_batching.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from yunshu_engine import batch_runner as vbr


class FakeRecovery:
    """Which rows are paused (``recovery.Recovery``): they go on at the next step of their driver."""

    def __init__(self, driver):
        self.driver, self.paused, self.late, self.seen = driver, [], None, []

    def give_way(self, handle):
        rows = [r for r in self.driver.rows if r[0].handle is handle]
        self.driver.rows = [r for r in self.driver.rows if r not in rows]
        self.paused += [SimpleNamespace(req=r[0], row=r) for r in rows]
        return bool(rows)

    def saw(self, exc):
        self.seen.append(exc)


class FakeDriver:
    """Round driver stand-in: one token per row per step, ``100 * n + step`` for the n-th admitted row."""

    def __init__(self):
        self.rows, self.removed, self.requests = [], [], []
        self.head = object()
        self.can_draft = True
        self.max_rows = 0
        self.apc = None  # RoundDriver always has it (None without a prefix cache)
        self.recovery, self.yields_to = FakeRecovery(self), None
        self.failed = []
        self.queued = []  # events of a next step that is queued on the device

    def add(self, req):
        n = len(self.requests)
        self.requests.append(req)
        self.rows.append([req, 0, n])
        self.max_rows = max(self.max_rows, len(self.rows))
        stats = getattr(req.handle, "stats", None)
        if stats is not None:  # as the driver: it says what the admitted row does
            stats.used_draft = bool(req.draft and self.can_draft)

    def remove(self, handle, *, failed=False):
        self.removed.append(handle)
        self.rows = [r for r in self.rows if r[0].handle is not handle]
        self.recovery.paused = [
            r for r in self.recovery.paused if r.req.handle is not handle
        ]

    def moving_bytes(self, handle):
        return 0

    def settle(self):
        out, self.queued = self.queued, []
        return out

    def hand_over(self, handle, to):
        to.rows += [r for r in self.rows if r[0].handle is handle]
        self.rows = [r for r in self.rows if r[0].handle is not handle]
        return True

    def busy(self):
        return bool(self.rows or self.recovery.paused)

    def flush_checkpoints(self):
        """The runner publishes captured APC checkpoints after emitting a step's tokens."""

    def planned_checkpoints(self, handle):
        return None

    def step(self):
        from yunshu_engine.round_driver.driver import Event

        out = []
        if not (self.yields_to is not None and self.yields_to()):
            back, self.recovery.paused = self.recovery.paused, []
            self.rows += [r.row for r in back]
        for row in self.rows:
            row[1] += 1
            done = row[1] >= row[0].max_tokens
            out.append(
                Event(
                    row[0].handle,
                    100 * row[2] + row[1],
                    None,
                    "length" if done else None,
                )
            )
        self.rows = [r for r in self.rows if r[1] < r[0].max_tokens]
        return out


@pytest.fixture
def runner():
    r = vbr.BatchRunner(SimpleNamespace(language_model=object()), processor=None)
    r.driver = FakeDriver()
    return r
