"""The draw probe's log parsing and first-difference search (numpy only)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))

import draw_probe as probe  # noqa: E402


def test_digest_and_top_values():
    row = np.array([0.5, 2.0, 1.0], dtype=np.float32)
    assert probe.top_values(row, 2) == "1:2,2:1"
    assert probe.digest(row) == probe.digest(row.copy())


def test_the_last_occurrence_of_a_position_counts_and_the_first_difference_is_found():
    on = (
        "PROBE pos=10 w=2 h=aa l=bb top=1:2\n"
        "PROBE pos=11 w=2 h=cc l=dd top=1:2\n"
        "PROBE pos=11 w=1 h=ee l=ff top=1:2\n"
    )
    off = "PROBE pos=10 w=1 h=aa l=bb top=1:2\nPROBE pos=11 w=1 h=ee l=99 top=1:2\n"
    d = probe.first_difference(probe.parse(on), probe.parse(off))
    assert d["pos"] == 11 and d["hidden_equal"] and not d["logits_equal"]
    assert probe.first_difference(probe.parse(off), probe.parse(off)) is None
