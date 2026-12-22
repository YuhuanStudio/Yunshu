"""An idle runner gives RAM cache entries back under host memory pressure (R2-MEMORY M14)."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from yunshu_engine.batch_runner import BatchRunner


def _runner(short, *, jobs=None, pending=()):
    submitted = []
    r = BatchRunner.__new__(BatchRunner)
    r.memory_gate = SimpleNamespace(pressure_shortfall=lambda: short)
    r.apc_manager = SimpleNamespace()
    r._executor = SimpleNamespace(submit=lambda fn: submitted.append(fn))
    r._lock = threading.Lock()
    r._pending, r._driver_jobs = list(pending), dict(jobs or {})
    return r, submitted


@pytest.mark.parametrize(
    ("short", "jobs", "pending", "sheds"),
    [
        (1 << 30, None, (), True),
        (0, None, (), False),
        (1 << 30, {1: object()}, (), False),  # the slice loop sheds by itself
        (1 << 30, None, (object(),), False),
    ],
)
def test_only_an_idle_runner_under_pressure_hands_a_shed_to_the_mlx_thread(
    short, jobs, pending, sheds
):
    r, submitted = _runner(short, jobs=jobs, pending=pending)
    r._idle_pressure_check()
    assert submitted == ([r._shed_under_pressure] if sheds else [])


def test_the_runner_starts_the_watch_thread(monkeypatch):
    from yunshu_engine import batch_runner

    looked = threading.Event()
    monkeypatch.setattr(batch_runner, "PRESSURE_WATCH_S", 0.01)
    monkeypatch.setattr(BatchRunner, "_idle_pressure_check", lambda self: looked.set())
    r = BatchRunner(object(), object(), apc_manager=SimpleNamespace())
    try:
        assert looked.wait(5), "no thread looks at the pressure of an idle runner"
    finally:
        r._pressure_stop.set()
