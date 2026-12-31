"""An idle runner gives RAM cache entries back under host memory pressure (R2-MEMORY M14)."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from yunshu_engine.batch_runner import BatchRunner
from yunshu_engine.memory_admission import HostMemory


def _runner(short, *, jobs=None, pending=()):
    submitted = []
    r = BatchRunner.__new__(BatchRunner)
    r.memory_gate = SimpleNamespace(
        pressure_shortfall=lambda: short,
        host=lambda: HostMemory(128 << 30, 64 << 30, 0),
        shed_bytes=0,
    )
    r.apc_manager = SimpleNamespace()
    r._executor = SimpleNamespace(submit=lambda fn: submitted.append(fn))
    r._lock = threading.Lock()
    r._pending, r._driver_jobs = list(pending), dict(jobs or {})
    r.driver = None  # "has work" asks it whether a live talk has a step due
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


@pytest.mark.parametrize(("gives_back", "sheds"), [(0.0, 2), (1.0, 6)])
def test_an_idle_runner_stops_shedding_when_it_does_not_help(gives_back, sheds):
    """``gives_back``: how much of each shed shows up as available memory (the host's warning level keeps asking)."""
    r, submitted = _runner(4 << 30)
    gate = r.memory_gate
    available = [64 << 30]
    gate.host = lambda: HostMemory(128 << 30, available[0], 0)
    for _ in range(6):
        before = len(submitted)
        r._idle_pressure_check()
        if len(submitted) > before:  # the MLX thread sheds one entry
            gate.shed_bytes += 1 << 30
            available[0] += int(gives_back * (1 << 30))
    assert len(submitted) == sheds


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
