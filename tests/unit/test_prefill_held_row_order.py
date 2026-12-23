"""While a prompt waits for memory, no younger prompt starts past it and it does not crowd out the others (B-527)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")

from yunshu_engine.round_driver.driver import RoundDriver


def _row(name, left, done=8, held=False):
    return SimpleNamespace(
        name=name,
        req=SimpleNamespace(ids=list(range(done + left))),
        done=done,
        hit=0,
        passed_s=0.0,
        memory_wait_until=1e12 if held else 0.0,
    )


def _order(rows):
    me = SimpleNamespace(_short_streak=0, _prefill_rate=0.0)
    me._short_first = lambda w: RoundDriver._short_first(me, w)
    return [r.name for r in RoundDriver._prefill_order(me, rows)]


def test_no_younger_prompt_starts_while_one_waits():
    held = _row("held", 40_000, held=True)
    newcomer = _row("new", 100, done=0)
    started = _row("started", 100)
    assert _order([held, newcomer, started]) == ["held", "started"]
    # an older one was there first
    older = _row("older", 40_000, done=0)
    assert "older" in _order([older, held, newcomer])
    assert _order([newcomer, _row("x", 100, done=0)]) == ["new", "x"]


def test_a_short_waiting_row_does_not_leave_a_long_one_one_step_in_many():
    short = _row("short", 100, held=True)
    long = _row("long", 40_000)
    assert _order([long, short]) == ["short", "long"]
