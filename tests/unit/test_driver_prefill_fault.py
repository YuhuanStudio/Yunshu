"""A prefill that raises ends only the rows of that step: rows already decoding keep their tokens (R2 E3)."""

from __future__ import annotations

import pytest

from tests.support.round_driver_generic_support import (  # noqa: F401,F811
    TinyLM,
    cpu_and_clear_log,  # noqa: F401,F811
    make,
    prompt,
    reference,
    request,
    run,
    tokens,
)

pytest.importorskip("mlx_vlm")


def _break_prefill(d, bad_handle):
    real = d.layer.prefill

    def prefill(row, *a, **k):
        if row.req.handle == bad_handle:
            raise RuntimeError("[metal::malloc] Insufficient Memory")
        return real(row, *a, **k)

    d.layer.prefill = prefill


def test_a_failed_prefill_leaves_the_decoding_row_alone():
    lm = TinyLM()
    ids = prompt(10)
    want = reference(lm, ids, 6)
    d = make(lm)
    good = request(lm, ids, n=6, handle="good")
    bad = request(lm, prompt(12, salt=3), n=4, handle="bad")
    d.add(good)
    got = []
    while not got:
        got += [e.token for e in d.step()]
    _break_prefill(d, "bad")
    d.add(bad)
    failed = []
    while d.busy():
        got += [e.token for e in d.step() if e.handle == "good"]
        failed += d.failed
    assert got == want
    assert [h for h, _ in failed] == ["bad"]
    assert "Insufficient Memory" in str(failed[0][1])
    assert failed[0][1].__traceback__ is None  # no frames holding the step's arrays


def test_a_lone_failed_prefill_leaves_the_driver_usable():
    lm = TinyLM()
    d = make(lm)
    _break_prefill(d, "bad")
    d.add(request(lm, prompt(12), n=4, handle="bad"))
    assert d.step() == []
    assert [h for h, _ in d.failed] == ["bad"] and not d.rows
    good = request(lm, prompt(10, salt=3), n=2, handle="good")
    assert len(tokens(run(d, [good]), "good")) == 2


def test_a_failure_after_the_step_evaluated_still_raises():
    lm = TinyLM()
    d = make(lm)

    def boom(*a, **k):
        raise RuntimeError("late")

    d._record_tail = boom
    d.add(request(lm, prompt(12), n=4, handle="a"))
    with pytest.raises(RuntimeError, match="late"):
        d.step()


def test_the_runner_fails_only_the_reported_job():
    from types import SimpleNamespace

    from yunshu_engine.batch_runner import BatchRunner

    r = BatchRunner.__new__(BatchRunner)
    emitted = []
    r._emit = lambda job, item: emitted.append((job, item))
    bad, good = SimpleNamespace(), SimpleNamespace()
    r._driver_jobs = {id(bad): bad, id(good): good}
    exc = RuntimeError("x")
    r._fail_rows(SimpleNamespace(failed=[(bad, exc)]))
    assert emitted == [(bad, exc)]
    assert list(r._driver_jobs.values()) == [good]
