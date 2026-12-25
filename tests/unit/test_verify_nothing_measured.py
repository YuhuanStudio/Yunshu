"""A run that measured nothing is never a PASS (B-589): tiny-qwen35 passed with 9 of 9 cells N/A."""

from __future__ import annotations

import pytest

from yunshu_verify import pairedspeed, report, runner


@pytest.mark.parametrize(
    "statuses", [["N/A"] * 9, ["EXCLUDED"], ["N/A", "EXCLUDED"]], ids=str
)
def test_only_not_applicable_cells_are_nothing_measured(statuses):
    assert runner.verdict(statuses, ["done"]) == runner.NOTHING


def test_one_measured_cell_still_passes_and_bad_ones_still_win():
    assert runner.verdict(["PASS", "N/A"]) == "PASS"
    assert runner.verdict(["N/A", "FAIL"]) == "FAIL"
    assert runner.verdict(["N/A"], ["INFRA"]) == "INFRA"
    assert runner.verdict([]) == "NOT_RUN"


def test_the_summary_says_how_many_ran():
    cells = [{"status": "N/A", "cell_id": f"c{i}"} for i in range(3)]
    text = "\n".join(
        report.summary("r", "quick", runner.verdict(["N/A"] * 3), cells, 1)
    )
    assert "NOTHING MEASURED" in text and "0 ran, 3 N/A, 0 skipped" in text


def test_speed_without_a_pair_is_not_a_pass():
    verdict, why = pairedspeed.overall([])
    assert verdict == "INCONCLUSIVE" and "nothing measured" in why[0]
    na = {"metric": "img", "verdict": "invalid", "na": True, "why": "no vision"}
    assert pairedspeed.overall([na])[0] == "N/A"
    # one measured cell beside it: the measurement decides
    assert pairedspeed.overall([na, {"metric": "d", "verdict": "ok"}]) == ("PASS", [])


def test_speed_with_a_measured_cell_still_passes():
    assert pairedspeed.overall([{"metric": "d", "verdict": "ok"}]) == ("PASS", [])
