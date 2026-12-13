"""SPEC-34 turn driver: the victim's view of a turn's tool calls (pure analysis, no server, no SDK)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

root = Path(__file__).parents[2] / "scripts/research"
sys.path.insert(0, str(root))
spec = importlib.util.spec_from_file_location("s34_turns", root / "s34_turns.py")
m = importlib.util.module_from_spec(spec)
sys.modules["s34_turns"] = m
spec.loader.exec_module(m)
import s28_coexist as sc  # noqa: E402


def _trace(rate_quiet=100.0, rate_call=50.0, calls=((20.0, 21.0),), end=30.0):
    times, cum, t, n = [], [], 0.0, 0
    while t < end:
        inside = any(a <= t <= b for a, b in calls)
        t += 5 / (rate_call if inside else rate_quiet)
        n += 5
        times.append(t)
        cum.append(n)
    return sc.DecodeTrace(times, cum, "x" * n, len)


def test_kept_inside_tool_calls_against_the_quiet_windows_around_the_turn():
    tr = _trace()
    s = m.summarize_turn(tr, [(20.0, 21.0)], (2.0, 10.0), (25.0, 29.0))
    assert abs(s["llm_alone_tps"] - 100) < 8
    assert 0.4 < s["llm_kept"] < 0.6
    assert s["during_s"] == 1.0


def test_steps_to_windows_and_record():
    steps = [{"step": "asr", "s": 1.0, "t0": 1.0, "t1": 2.0}, {"step": "x", "s": 0.1}]
    assert m.tool_windows(steps) == [(1.0, 2.0)]
    rec = m.turn_record(
        "base",
        "voice",
        2,
        5.0,
        steps,
        [
            {"llm_kept": 0.4, "max_gap_during_ms": 100.0},
            {"llm_kept": 0.6, "max_gap_during_ms": 300.0},
        ],
        True,
        None,
    )
    assert rec["llm_kept"] == 0.5 and rec["worst_gap_ms"] == 300.0
    assert all("t0" not in s for s in rec["steps"])
