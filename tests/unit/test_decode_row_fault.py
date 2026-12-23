"""One row's failing processor or constraint ends that request only, at prefill or mid-decode (B-009)."""

from __future__ import annotations

import pytest

from tests.support.round_driver_generic_support import (  # noqa: F401,F811
    TinyLM,
    cpu_and_clear_log,  # noqa: F401,F811
    make,
    prompt,
    reference,
    request,
)

pytest.importorskip("mlx_vlm")

from yunshu_engine.round_driver import driver as drv


class _Boom:
    """A logits processor that raises on its ``at``-th draw."""

    def __init__(self, at):
        self.at, self.calls = at, 0

    def __call__(self, tokens, logits):
        self.calls += 1
        if self.calls >= self.at:
            raise ValueError("bad processor")
        return logits


class _BadGuide:
    """A guide whose matcher breaks on the ``at``-th accepted token."""

    words = 4
    constrained = True
    fault = None

    def __init__(self, at):
        self.at, self.fed = at, 0

    def mask(self):
        return None

    def arms(self, token):
        return False

    def feed(self, token):
        self.fed += 1
        if self.fed >= self.at:
            raise RuntimeError("matcher broke")
        return True

    def plan(self, drafts, n):
        return None

    def checkpoint(self):
        return self.fed

    def restore(self, saved):
        self.fed = saved


@pytest.mark.parametrize(
    "bad",
    [
        {"processors": [_Boom(1)]},
        {"processors": [_Boom(3)]},
        {"guide": _BadGuide(1)},
        {"guide": _BadGuide(3)},
    ],
    ids=["processor-first", "processor-later", "guide-first", "guide-later"],
)
def test_only_the_broken_row_fails(bad):
    lm = TinyLM()
    ids = prompt(10)
    want = reference(lm, ids, 6)
    d = make(lm)
    d.add(request(lm, ids, n=6, handle="good"))
    d.add(request(lm, prompt(12, salt=3), n=6, handle="bad", **bad))
    got, faults = [], []
    while d.busy():
        events = d.step()
        got += [e.token for e in events if e.handle == "good"]
        faults += [e.fault for e in events if e.handle == "bad" and e.fault]
        faults += [exc for h, exc in d.failed if h == "bad"]
    assert got == want
    assert len(faults) == 1 and not d.rows


def test_a_metal_out_of_memory_is_not_taken_for_a_row_fault():
    lm = TinyLM()
    d = make(lm)

    def oom(*a, **k):
        raise RuntimeError("[metal::malloc] Insufficient Memory")

    d.add(request(lm, prompt(10), n=6, handle="a", processors=[oom]))
    with pytest.raises(RuntimeError, match="Insufficient Memory"):
        while d.busy():
            d.step()
            if d.failed:
                raise d.failed[0][1]


def test_the_mark_of_an_unrestorable_window_is_not_a_fault():
    """``row.broken`` is the decode sets' own flag (a window that could not be undone); a row's own failure is kept apart."""
    row = drv._Row(req=None, cache=None, mtp_cache=None)
    assert row.broken is False and row.code_fault is None


@pytest.mark.parametrize(
    "text",
    [
        "[METAL] Command buffer execution failed: Caused GPU Timeout Error",
        "[METAL] Command buffer execution failed: Caused GPU Hang Error",
        "[metal::malloc] Attempting to allocate 1 bytes which is greater than the maximum",
    ],
)
def test_a_gpu_failure_read_inside_a_processor_ends_every_row(text):
    lm = TinyLM()
    d = make(lm)

    def gpu(*a, **k):
        raise RuntimeError(text)

    d.add(request(lm, prompt(10), n=6, handle="good"))
    d.add(request(lm, prompt(12, salt=3), n=6, handle="bad", processors=[gpu]))
    with pytest.raises(RuntimeError, match="metal|METAL"):
        while d.busy():
            d.step()
            if d.failed:
                raise d.failed[0][1]


def test_a_row_whose_window_could_not_be_undone_is_not_stepped_again():
    lm = TinyLM()
    d = make(lm)
    d.add(request(lm, prompt(10), n=6, handle="a"))
    d.step()
    d.rows[0].broken = True
    d.step()
    assert not d.rows and [h for h, _ in d.failed] == ["a"]
