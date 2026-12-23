"""The row 5 profile's shares and pre-registered verdict (CPU)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "gdn_rows_profile",
    Path(__file__).resolve().parents[2] / "scripts/research/gdn_rows_profile.py",
)
profile = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(profile)


def test_shares_are_of_the_summed_verify_time_and_unmeasured_rounds_are_left_out() -> (
    None
):
    rounds = [((8, 8), 100.0), ((8, 8), 100.0), ((3, 9), 50.0)]
    got = profile.summarise(rounds, {(8, 8): (10.0, 6.0, 7.0)})
    assert got["packed_rounds"] == 3 and got["measured_rounds"] == 2
    assert got["extra_rows_share"] == 0.04 and got["step_a_saving_share"] == 0.03


def test_under_three_percent_in_both_cells_refutes_the_idea() -> None:
    low = {"measured_rounds": 5, "extra_rows_share": 0.029}
    high = {"measured_rounds": 5, "extra_rows_share": 0.031}
    assert profile.verdict({"c4": low, "c8": low}) == "refuted"
    assert profile.verdict({"c4": low, "c8": high}) == "open"
    assert (
        profile.verdict({"c4": high, "c8": {**low, "measured_rounds": 0}}) == "no-data"
    )
