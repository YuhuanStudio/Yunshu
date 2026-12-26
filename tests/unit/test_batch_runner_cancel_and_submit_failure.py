"""MS-010: a cancelled queued request never prefills; a failing executor or a crash outside the slice
handler ends every request with a terminal instead of leaving consumers waiting."""

import threading
from contextlib import nullcontext
from types import SimpleNamespace

import mlx.core as mx  # noqa: F401  (batch_runner imports it)
import pytest

from yunshu_engine import fallbacks
from yunshu_engine.batch_runner import BatchRunner


def _runner(jobs):
    r = object.__new__(BatchRunner)
    r._lock = threading.Lock()
    r._pending = list(jobs)
    r._driving = True
    r._driver_jobs = {}
    r._prefix_producers = []
    r.driver = SimpleNamespace(remove=lambda j: None)
    r._background_driver = None
    r.emitted = []
    r.admitted = []
    r._emit = lambda job, item: (
        r.emitted.append((job.name, item)),
        setattr(job, "terminal", True),
    )
    r.inflight = lambda: len(r._pending)
    r._drained = lambda: None
    r._schedule = lambda: None
    r._admit = lambda job, alone: r.admitted.append(job.name)
    r._memory_wait = lambda job, active: False
    r._prefix_wait = lambda job: False
    r._disk_prefetch_wait = lambda job, running: False
    r._track_prefix_producer = lambda job: None
    r._shed_under_pressure = lambda: None
    r._step_driver = lambda primary=False: None
    return r


def _job(name, cancelled=False):
    ev = threading.Event()
    if cancelled:
        ev.set()
    return SimpleNamespace(
        name=name,
        cancel_event=ev,
        abandoned=False,
        terminal=False,
        priority=0,
        subagent=False,
        last_service=0.0,
        queued=0.0,
        stats=SimpleNamespace(finish_reason=None, t_first=None, queue_reason=None),
        driver=None,
    )


def test_cancelled_queued_job_is_never_admitted():
    gone, live = _job("gone", cancelled=True), _job("live")
    r = _runner([gone, live])
    r._drive_slice_body(False)
    assert r.admitted == ["live"]  # no prefill work for the request nobody waits for
    assert ("gone", r.emitted[0][1]) and r.emitted[0][0] == "gone"
    assert gone.stats.finish_reason == "cancel"


def test_job_cancelled_while_parked_for_memory_is_dropped_on_the_next_slice():
    job = _job("held")
    r = _runner([job])
    r._memory_wait = lambda j, active: True  # parked: waiting for memory
    r._drive_slice_body(False)
    assert r.admitted == [] and r._pending == [job]
    job.cancel_event.set()
    r._drive_slice_body(False)
    assert r.admitted == [] and r._pending == []
    assert job.terminal and job.stats.finish_reason == "cancel"


def test_executor_submit_failure_fails_the_request():
    job = _job("a")
    r = _runner([job])
    r._pending = [job]

    def refuse(fn):
        raise RuntimeError("executor shut down")

    r._executor = SimpleNamespace(submit=refuse)
    r._driving = True
    before = fallbacks.counts().get("runner_schedule_failed", {}).get("count", 0)
    BatchRunner._schedule(r)
    assert fallbacks.counts()["runner_schedule_failed"]["count"] == before + 1
    assert job.terminal and isinstance(r.emitted[0][1], RuntimeError)
    assert r._driving is False and r._pending == []


def test_crash_outside_the_slice_handler_fails_the_requests_not_hangs_them():
    job = _job("a")
    r = _runner([job])
    r.busy_meter = SimpleNamespace(span=nullcontext)

    def boom():
        raise OSError("wired probe")

    r._hold_wired_limit = boom
    r._executor = object()
    before = fallbacks.counts().get("runner_slice_crashed", {}).get("count", 0)
    # on the executor thread: must not raise, must end the job
    BatchRunner._drive_slice(r)
    assert fallbacks.counts()["runner_slice_crashed"]["count"] == before + 1
    assert job.terminal and isinstance(r.emitted[0][1], OSError)
    assert r._driving is False


def test_inline_drive_still_raises(  # tests / direct use: the caller sees the crash
):
    r = _runner([_job("a")])
    r.busy_meter = SimpleNamespace(span=nullcontext)
    r._hold_wired_limit = lambda: (_ for _ in ()).throw(OSError("x"))
    with pytest.raises(OSError):
        BatchRunner._drive_slice(r, resubmit=False)


def test_a_raising_fallback_counter_cannot_skip_failing_the_requests(monkeypatch):
    def broken(kind, message):
        raise RuntimeError("message callable failed")

    monkeypatch.setattr(fallbacks, "record", broken)
    job = _job("a")
    r = _runner([job])
    r.busy_meter = SimpleNamespace(span=nullcontext)
    r._hold_wired_limit = lambda: (_ for _ in ()).throw(OSError("wired probe"))
    r._executor = object()
    BatchRunner._drive_slice(r)
    assert job.terminal and isinstance(r.emitted[0][1], OSError) and r._driving is False

    job2 = _job("b")
    r2 = _runner([job2])
    r2._pending = [job2]
    r2._executor = SimpleNamespace(
        submit=lambda fn: (_ for _ in ()).throw(RuntimeError("down"))
    )
    BatchRunner._schedule(r2)
    assert job2.terminal and isinstance(r2.emitted[0][1], RuntimeError)
