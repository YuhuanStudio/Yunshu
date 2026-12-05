"""Partial rows rebuilt from events, the residency count in the job timeout, and no early stop on one residency."""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import pairedspeed as ps  # noqa: E402

DEC = ps.Workload("decode", 0, 60)


def test_partial_rows_from_events_never_decide():
    rng = random.Random(21)
    events = []
    for res in range(4):
        for _ in range(8):
            events.append(
                {
                    "t": "pair",
                    "workload": DEC.name,
                    "base": 80.0 * (1 + rng.gauss(0, 0.01)),
                    "cand": 80.0 * (1 + rng.gauss(0, 0.01)),
                    "residency": res,
                }
            )
    rows, _ = ps.rows_from_events(events, [DEC], 2.0)
    assert rows[0]["partial"] is True
    assert rows[0]["residency_pairs"] == [8, 8, 8, 8]
    assert rows[0]["verdict"] == "inconclusive"


def test_speed_timeout_counts_every_residency_restart():
    src = (
        Path(__file__).resolve().parents[2]
        / "python"
        / "yunshu_verify"
        / "abstages_speed.py"
    ).read_text()
    assert ps.RESIDENCIES == 4
    assert "1 + 2 * (ps.RESIDENCIES - 1)" in src


def test_a_planned_reload_does_not_stop_a_cell_on_one_residency():
    rng = random.Random(22)
    run = ps.Run()
    run.pairs[DEC.name] = {
        "base": [80.0 * (1 + rng.gauss(0, 0.002)) for _ in range(40)],
        "cand": [80.0 * (1 + rng.gauss(0, 0.002)) for _ in range(40)],
    }
    run.res[DEC.name] = [0] * 40
    live = ps.decide(run, [DEC], 40, 2.0, halved=4)
    assert live == [DEC]
    assert DEC.name not in run.stopped
