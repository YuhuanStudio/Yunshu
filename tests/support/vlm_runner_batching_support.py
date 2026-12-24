"""Shared helpers of test_vlm_runner_batching.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from yunshu_engine import batch_runner as vbr


class FakeDriver:
    """Round driver stand-in: one token per row per step, ``100 * n + step`` for the n-th admitted row."""

    def __init__(self):
        self.rows, self.removed, self.requests = [], [], []
        self.head = object()
        self.can_draft = True
        self.max_rows = 0
        self.apc = None  # RoundDriver always has it (None without a prefix cache)

    def add(self, req):
        n = len(self.requests)
        self.requests.append(req)
        self.rows.append([req, 0, n])
        self.max_rows = max(self.max_rows, len(self.rows))

    def remove(self, handle, *, failed=False):
        self.removed.append(handle)
        self.rows = [r for r in self.rows if r[0].handle is not handle]

    def moving_bytes(self, handle):
        return 0

    def hand_over(self, handle, to):
        to.rows += [r for r in self.rows if r[0].handle is handle]
        self.rows = [r for r in self.rows if r[0].handle is not handle]
        return []

    def busy(self):
        return bool(self.rows)

    def flush_checkpoints(self):
        """The runner publishes captured APC checkpoints after emitting a step's tokens."""

    def planned_checkpoints(self, handle):
        return None

    def step(self):
        from yunshu_engine.round_driver.driver import Event

        out = []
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
