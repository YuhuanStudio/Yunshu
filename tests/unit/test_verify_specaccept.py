"""Speculative-decode proxy: mean accepted length from hand-built x_yunshu spec dicts, and the bound check.

Pure functions only: no model, no MLX import.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify.specaccept import judge, mean_accepted_length  # noqa: E402


def _spec(drafted=8, accepted=6, rounds=2):
    return {
        "mode": "mtp",
        "drafted": drafted,
        "accepted": accepted,
        "acceptance_rate": 0.75,
        "rounds": rounds,
    }


def test_mean_accepted_length_counts_bonus_token():
    # 6 accepted drafts over 2 rounds: 3 per round plus the bonus token = 4.0 committed per round
    assert mean_accepted_length(_spec(accepted=6, rounds=2)) == 4.0


def test_mean_accepted_length_zero_accepts_is_one_token_per_round():
    assert mean_accepted_length(_spec(drafted=8, accepted=0, rounds=4)) == 1.0


def test_mean_accepted_length_none_when_row_did_not_draft():
    assert mean_accepted_length(None) is None
    assert mean_accepted_length({}) is None
    assert (
        mean_accepted_length({"mode": "mtp", "drafted": None, "accepted": None}) is None
    )
    assert (
        mean_accepted_length(
            {"mode": "mtp", "drafted": 0, "accepted": None, "rounds": None}
        )
        is None
    )


def test_mean_accepted_length_none_without_rounds():
    # x_yunshu omits "rounds" when the counter is zero
    assert mean_accepted_length({"mode": "mtp", "drafted": 4, "accepted": 2}) is None


def test_mean_accepted_length_ignores_acceptance_rate_and_depth_fields():
    spec = _spec(drafted=10, accepted=5, rounds=5)
    spec["per_depth"] = [{"depth": 0, "drafted": 5, "accepted": 5}]
    spec["position_basis"] = "depth"
    assert mean_accepted_length(spec) == 2.0


def test_judge_all_within_bound_returns_empty():
    rows = {"code": 3.0, "chat": 2.5}
    reference = {"code": 3.0, "chat": 2.5}
    assert judge(rows, reference) == []


def test_judge_just_inside_tolerance_passes():
    # reference 3.0 with tol 2% gives a floor of 2.94; 2.95 is above it
    assert judge({"code": 2.95}, {"code": 3.0}, tol_rel=0.02) == []


def test_judge_below_bound_fails():
    reasons = judge({"code": 2.9}, {"code": 3.0}, tol_rel=0.02)
    assert len(reasons) == 1
    assert reasons[0].startswith(
        "code: mean accepted length 2.9000 below reference 3.0000"
    )


def test_judge_custom_tolerance():
    assert judge({"code": 2.9}, {"code": 3.0}, tol_rel=0.05) == []
    assert judge({"code": 2.8}, {"code": 3.0}, tol_rel=0.05) != []


def test_judge_none_row_means_drafter_did_not_engage():
    reasons = judge({"code": None}, {"code": 3.0})
    assert reasons == ["code: drafter did not engage (no mean accepted length)"]


def test_judge_prompt_missing_from_reference():
    reasons = judge({"new-prompt": 3.0}, {"code": 3.0})
    assert reasons == ["new-prompt: prompt missing from reference"]


def test_judge_missing_reference_takes_precedence_over_none_value():
    reasons = judge({"new-prompt": None}, {})
    assert reasons == ["new-prompt: prompt missing from reference"]


def test_judge_reports_each_failing_prompt_in_row_order():
    rows = {"a": 1.0, "b": None, "c": 5.0, "d": 2.0}
    reference = {"a": 3.0, "b": 3.0, "c": 3.0}
    reasons = judge(rows, reference)
    assert [r.split(":")[0] for r in reasons] == ["a", "b", "d"]
