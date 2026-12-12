"""SPEC-28 driver: the window arithmetic (tokens/s alone vs during aux calls, decode stall) on a synthetic stream."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "s28_coexist", Path(__file__).parents[2] / "scripts/research/s28_coexist.py"
)
m = importlib.util.module_from_spec(spec)
sys.modules["s28_coexist"] = m
spec.loader.exec_module(m)


def _stream(
    rate_alone=100.0, rate_during=40.0, calls=((10.0, 11.0), (14.0, 15.0)), end=20.0
):
    """One token per char; chunks of 5 tokens; the rate drops inside the call windows."""
    times, cum, t, n = [], [], 0.0, 0
    while t < end:
        inside = any(a <= t <= b for a, b in calls)
        t += 5 / (rate_during if inside else rate_alone)
        n += 5
        times.append(t)
        cum.append(n)
    return m.DecodeTrace(times, cum, "x" * n, len)


def test_rate_alone_vs_during():
    calls = [(10.0, 11.0), (14.0, 15.0)]
    tr = _stream(calls=tuple(calls))
    s = m.summarize(tr, calls, (1.0, 19.0), margin=0.3)
    assert abs(s["llm_alone_tps"] - 100) < 8
    assert abs(s["llm_during_tps"] - 40) < 8
    assert 0.3 < s["llm_kept"] < 0.5
    assert s["during_s"] == 2.0


def test_stall_is_the_longest_gap_in_the_call_window():
    # a 600 ms hole in decode inside the call
    times = [i * 0.05 for i in range(1, 100)]
    times = [t for t in times if not (2.0 < t < 2.6)]
    tr = m.DecodeTrace(
        times, list(range(5, 5 * len(times) + 1, 5)), "x" * (5 * len(times)), len
    )
    s = m.summarize(tr, [(1.9, 2.7)], (0.5, 4.5), margin=0.2)
    assert s["max_gap_during_ms"] >= 600
    assert s["p95_gap_alone_ms"] <= 60


def test_complement_and_merge():
    assert m.merge_intervals([(3, 4), (1, 2), (1.5, 2.5)]) == [(1, 2.5), (3, 4)]
    assert m.complement((0, 10), [(2, 3)], 0.5) == [(0, 1.5), (3.5, 10)]


def test_error_rates():
    assert m.cer("hello world", "hello world") == 0
    assert m.wer("the cat sat", "the dog sat") == 1 / 3
    assert m.pctl([1, 2, 3, 4], 0.5) == 2.5
    assert m.pctl([], 0.5) is None
