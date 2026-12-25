"""A failing driver.remove inside the slice failure handler must not strand other jobs."""

import threading
from types import SimpleNamespace

import mlx.core as mx  # noqa: F401  (batch_runner imports it)

from yunshu_engine.batch_runner import BatchRunner


def test_slice_failure_handler_survives_remove_raising(caplog):
    runner = object.__new__(BatchRunner)
    runner._lock = threading.Lock()
    runner._pending = []
    runner._driving = True
    jobs = [SimpleNamespace(driver=None, name=n) for n in ("a", "b", "c")]
    runner._driver_jobs = {i: j for i, j in enumerate(jobs)}
    emitted = []
    removed = []

    def remove(job, *, failed=False):
        assert failed  # a failed step: nothing of the row is stored
        removed.append(job.name)
        raise RuntimeError("corrupted batch")

    runner.driver = SimpleNamespace(remove=remove)
    runner._emit = lambda job, exc: emitted.append(job.name)
    runner._stopped = lambda j: False

    def boom():
        raise ValueError("step failed")

    runner.inflight = boom
    runner._drained = lambda: None
    runner._schedule = lambda: emitted.append("rescheduled")

    runner._drive_slice_body(True)

    assert emitted == ["a", "b", "c"]
    assert removed == ["a", "b", "c"]
    assert runner._driver_jobs == {}
    assert runner._driving is False
    assert (
        "driver.remove failed" in caplog.text
    )  # the suppressed failure leaves a trace


def test_slice_failure_finishes_cancelled_jobs_popped_before_the_failure():
    """A stopped job leaves ``_pending`` first; if releasing the first one raises, every stopped job still gets a terminal
    (a consumer waiting on its output must not hang)."""
    runner = object.__new__(BatchRunner)
    runner._lock = threading.Lock()
    stopped = [
        SimpleNamespace(
            driver=None, name=n, stopped=True, cancel_event=None, priority=0
        )
        for n in ("x", "y")
    ]
    runner._pending = list(stopped)
    runner._driving = True
    runner._driver_jobs = {}
    runner.driver = None
    emitted = []
    runner._emit = lambda job, item: emitted.append((job.name, item))
    runner._stopped = lambda j: j.stopped

    def release(job):
        raise RuntimeError("release failed")

    runner._restore_release = release
    runner._drained = lambda: None
    runner._schedule = lambda: None
    runner.inflight = lambda: 0

    runner._drive_slice_body(True)

    assert sorted(n for n, _ in emitted) == ["x", "y"]
    assert all(isinstance(item, RuntimeError) for _, item in emitted)
