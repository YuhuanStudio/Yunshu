"""Failures at every point of a driver step, for ``test_failed_step_recovery.py`` and its Metal twin.

``Breaker`` counts the points where a step touches the device (each evaluation, forward, draw, commit, join and release) and
raises at the ones it is told to. Before it raises it overwrites every array of the rows that took part, in place: a recovery
that still read one of them would answer something else.
"""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import mlx.core as mx

from yunshu_engine.round_driver import driver as drv

OOM = "[metal::malloc] Attempting to allocate 1 bytes which is greater than the maximum allowed buffer size"
TIMEOUT = "[METAL] Command buffer execution failed: Caused GPU Timeout Error"


def no_recovery():
    """The recovery of a stand-in driver: nothing is paused, nothing has failed."""
    return SimpleNamespace(
        drop=lambda handle: [],
        room=0,
        late=None,
        inside=False,
        saw=lambda exc: None,
        forget_late=lambda: None,
    )


def spoil(driver) -> None:
    """What a failed command may leave behind: garbage in every array of the rows that took part. Until its first evaluation a
    prefill writes its own rows only, and the others were evaluated before it (``_prefill_isolated``)."""
    part = {id(r) for r in driver._prefill_rows}
    arrays: list = []
    if not driver._prefill_open:
        arrays += driver.batch.arrays()
        slots = getattr(driver.head, "slots", None)
        arrays += slots.arrays() if slots is not None else []
        part |= {id(r) for r in [*driver.batch.rows, *driver._pending_join]}
        part |= {id(r) for r in driver.rows if r.pending is not None}
    for r in driver.rows:
        if id(r) in part:
            for cache in (r.cache, r.mtp_cache):
                if cache:
                    arrays += drv.cache_buffers(cache)
    for a in arrays:
        if a is not None and a.size:
            a[...] = mx.zeros_like(a)


class Breaker:
    """``fire(n, driver)`` decides for the n-th point of the run whether it fails, and with which text."""

    def __init__(self, driver, fire):
        self.driver, self.fire = driver, fire
        self.points = self.fired = 0
        self.names: list[str] = []
        self.inside = False
        self.copying = False  # a copy for a cache runs: the rows were evaluated before it and are only read

    def point(self, name: str) -> None:
        if not self.inside:
            return
        n, self.points = self.points, self.points + 1
        self.names.append(name)
        text = self.fire(n, self.driver)
        if text:
            self.fired += 1
            self.inside = False  # the recovery itself runs on a working device
            if not (self.copying and text == OOM):  # a refused copy touched nothing
                spoil(self.driver)
            raise RuntimeError(text)

    @contextmanager
    def installed(self, monkeypatch):
        d = self.driver

        def wrap(owner, name, after=False):
            real = getattr(owner, name)

            def call(*a, **k):
                if after:
                    got = real(*a, **k)
                    self.point(f"after {name}")
                    return got
                self.point(name)
                return real(*a, **k)

            m.setattr(owner, name, call)

        def copies(name):
            real = getattr(d, name)

            def call(*a, **k):
                self.copying = True
                try:
                    return real(*a, **k)
                finally:
                    self.copying = False

            m.setattr(d, name, call)

        with monkeypatch.context() as m:
            real_step = d._step_impl

            def step():
                self.inside = True
                try:
                    return real_step()
                finally:
                    self.inside = False

            m.setattr(d, "_step_impl", step)
            wrap(mx, "eval")
            wrap(mx, "async_eval")
            if hasattr(d.batch, "forward"):  # a drafter batch has its own step
                wrap(d.batch, "forward")
            wrap(d, "_draw")
            for name in (
                "_record_tail",
                "_flush_pending",
                "_store_reply",
                "_store_checkpoint",
                "_restore",
                "_republish_reference",
                "_republish_restore",
            ):
                if hasattr(d, name):
                    copies(name)
            wrap(d, "_release")
            wrap(d.batch, "join", after=True)
            wrap(d.batch, "commit_window", after=True)
            wrap(
                d, "_emit", after=True
            )  # the token is out, the rest of the step is not
            yield self


def drive(driver, requests, *, join_after=None, limit=3000):
    """Run ``requests`` to the end: ``({handle: [(token, logprob), ...]}, {handle: exception}, finishes)``."""
    out: dict = {r.handle: [] for r in requests}
    failed: dict = {}
    finish: dict = {}
    todo = list(requests)
    steps = 0
    while todo or driver.busy():
        while todo and steps >= (join_after or {}).get(todo[0].handle, 0):
            driver.add(todo.pop(0))
        for e in driver.step():
            assert e.handle not in finish, "a token after the end"
            lp = None if e.logprob is None else round(e.logprob["logprob"], 3)
            out[e.handle].append((e.token, lp))
            if e.finish:
                finish[e.handle] = e.finish
        for handle, exc in driver.failed:
            assert handle not in failed and handle not in finish
            failed[handle] = exc
        steps += 1
        assert steps < limit, "the driver does not come to an end"
    return out, failed, finish


def run_broken(new, requests, monkeypatch, fire, **kw):
    """``drive`` with a new driver whose points fail as ``fire`` says: ``(what drive returns, the breaker)``."""
    from tests.support.driver_layers import assert_no_row_state
    from yunshu_engine.round_driver import replay

    replay.clear()  # a kept prompt tail of the run before saves this one some points
    driver = new()
    breaker = Breaker(driver, fire)
    with breaker.installed(monkeypatch):
        got = drive(driver, requests, **kw)
    assert_no_row_state(driver)
    assert not driver.recovery.paused
    return got, breaker


def sweep(new, requests, monkeypatch, text, stride, *, sizes=None, **kw):
    """One run without a failure, then one for every ``stride``-th of its points with that point failing: the same tokens, the
    same ends. ``requests()`` makes the requests of a run. Returns the breaker of the run without a failure."""
    want, probe = run_broken(new, requests(), monkeypatch, lambda n, d: None, **kw)
    names = probe.names
    if sizes:
        assert [len(t) for t in want[0].values()] == sizes
    seen = {"forward", "_draw", "_release", "after join", "after _emit"}
    assert seen - {"forward", "_draw"} < set(names), set(names)
    for at in range(0, len(names), stride):
        (out, failed, finish), breaker = run_broken(
            new,
            requests(),
            monkeypatch,
            lambda n, d, at=at: text if n == at else None,
            **kw,
        )
        # how deep a row drafts follows the clock, so a run may have some points fewer
        assert breaker.fired == 1 or at > len(names) // 2
        # a prompt that has no token yet and fails in its own prefill ends alone, as before; its neighbours never notice
        alone = {h for h in failed if not out[h]}
        assert set(failed) == alone, (at, names[at], failed)
        for h in want[0]:
            if h not in alone:
                first = next(
                    (
                        i
                        for i, (x, y) in enumerate(
                            zip(out[h], want[0][h], strict=False)
                        )
                        if x != y
                    ),
                    None,
                )
                assert first is None, (
                    at,
                    names[at],
                    h,
                    first,
                    out[h][first],
                    want[0][h][first],
                )
                assert len(out[h]) == len(want[0][h])
                assert finish[h] == want[2][h]
    return probe
