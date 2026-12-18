import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts" / "research"))

import atd_corun  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_schedule_charges_wait_to_atd_latency():
    clock = Clock()

    def decode():
        clock.t += 0.020

    def atd(_i):
        clock.t += 0.050

    lat, steps, elapsed = atd_corun.run_schedule(
        decode, atd, seconds=1.0, period_s=0.32, clock=clock
    )
    assert len(lat) >= 3
    # a chunk waits at most one decode step (20 ms) plus its own 50 ms
    assert all(50 <= x <= 71 for x in lat), lat
    assert steps > 20 and elapsed >= 1.0


def test_schedule_without_atd_counts_steps():
    clock = Clock()

    def decode():
        clock.t += 0.010

    lat, steps, _ = atd_corun.run_schedule(
        decode, None, seconds=0.5, period_s=0.32, clock=clock
    )
    assert lat == [] and steps == 50


def test_summarize_requires_samples():
    import pytest

    with pytest.raises(ValueError):
        atd_corun.summarize([1.0, 2.0], skip=5)
    assert atd_corun.summarize([1.0, 2.0, 3.0], skip=1)["n"] == 2
