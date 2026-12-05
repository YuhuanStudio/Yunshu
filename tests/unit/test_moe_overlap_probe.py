"""The MoE overlap probe's counting is plain numpy."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))

import moe_overlap_probe as probe  # noqa: E402


def test_unique_stats_counts_distinct_experts():
    pick = np.array([[1, 2, 3], [3, 4, 5]])
    assert probe.unique_stats(pick) == (5, 6)


def test_summarize_reports_the_saved_share():
    table = {4: [2, 20, 64]}
    s = probe.summarize(table)[4]
    assert s["unique"] == 10 and s["picks"] == 32
    assert abs(s["saved"] - (1 - 20 / 64)) < 1e-9
