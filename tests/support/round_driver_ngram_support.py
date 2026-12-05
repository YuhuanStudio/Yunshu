"""Shared helpers of test_round_driver_ngram.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import itertools
import time as _time
from types import SimpleNamespace

import pytest

from tests.support.round_driver_generic_support import prompt_kwargs
from yunshu_engine.round_driver import driver as drv  # noqa: E402
from yunshu_engine.round_driver import generic as _generic  # noqa: E402


class _TickClock:
    """``time`` for the round driver's step timing: ``perf_counter`` advances 1 ms per call, whatever the machine does.

    The n-gram drafter picks its window depth from the measured wall-clock cost of a step at each window length
    (``allocate.window_depth``), so on a loaded CPU (the full suite at ``-n 12``) a window of one forward could look
    several times dearer than a plain step; the row then decoded plain and a test that expects drafts (or a rejected
    draft) failed. With the ticking clock every step costs the same, so which windows draft is a function of the
    tokens alone."""

    def __init__(self):
        self._ticks = itertools.count()

    def perf_counter(self):
        return next(self._ticks) * 1e-3

    def __getattr__(self, name):
        return getattr(_time, name)


@pytest.fixture(autouse=True)
def tick_clock(monkeypatch):
    clock = _TickClock()
    monkeypatch.setattr(drv, "time", clock)
    monkeypatch.setattr(_generic, "time", clock)
    return clock


class Handle:
    def __init__(self):
        self.stats = SimpleNamespace(
            spec_drafted=0,
            spec_accepted=0,
            spec_rounds=0,
            spec_copy_rounds=0,
            spec_copy_tokens=0,
            spec_mode=None,
        )


def handle():
    return Handle()


def req(lm, ids, n=40, h=None, ngram=True, **kw):
    return drv.Request(
        ids,
        n,
        handle=h if h is not None else handle(),
        prompt_kwargs=prompt_kwargs(lm, ids),
        draft=False,
        ngram=ngram,
        **kw,
    )
