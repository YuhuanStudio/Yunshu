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

    def remove(job):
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
