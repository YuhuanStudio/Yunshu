"""The dedup bound's pick and logit builders (numpy only)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))

import moe_dedup_bound as bound  # noqa: E402


def test_picks_are_distinct_per_row_and_stay_in_the_pool():
    picks = bound.build_picks(16, 256, 8, 50, seed=1)
    assert picks.shape == (16, 8)
    assert all(len(set(row)) == 8 for row in picks.tolist())
    assert np.unique(picks).size <= 50


def test_logits_top_k_are_the_picks():
    picks = bound.build_picks(4, 256, 8, 20, seed=2)
    logits = bound.logits_for(picks, 256)
    for r in range(4):
        top = np.argsort(-logits[r])[:8]
        assert top.tolist() == picks[r].tolist()
