"""The driver opens every row's window before the window forward and aborts them all when the forward fails."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from yunshu_engine.round_driver.driver import RoundDriver


class Row(str):
    speech_tap = None  # the forward asks every driver row whether it speaks


class Batch:
    def __init__(self, fail: bool = False):
        self.fail, self.events = fail, []

    def begin_window(self, row, n):
        self.events.append(("begin", row, n))

    def forward(self, lens, tokens):
        self.events.append(("forward", tuple(lens)))
        if self.fail:
            raise RuntimeError("boom")
        return "logits"

    def abort(self):
        self.events.append(("abort",))


def test_windows_open_before_the_forward():
    b = Batch()
    out = RoundDriver._forward(
        SimpleNamespace(batch=b), [Row("a"), Row("b")], [1, 3], None
    )
    assert out == "logits"
    assert b.events == [("begin", "a", 1), ("begin", "b", 3), ("forward", (1, 3))]


def test_a_failed_forward_aborts_every_open_window():
    b = Batch(fail=True)
    with pytest.raises(RuntimeError):
        RoundDriver._forward(SimpleNamespace(batch=b), [Row("a")], [2], None)
    assert b.events[-1] == ("abort",)
