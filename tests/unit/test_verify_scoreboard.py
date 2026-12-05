import json

from yunshu_verify import scoreboard as sb


def _run(tmp_path, name, overall, gpu=10.0, stages=(), started=1.0):
    d = tmp_path / "ab" / name
    d.mkdir(parents=True)
    (d / "verdict.json").write_text(
        json.dumps(
            {
                "label": name,
                "overall": overall,
                "gpu_minutes": gpu,
                "stages": list(stages),
                "started": started,
            }
        )
    )


def test_scoreboard_counts_decisive_infra_aa_and_mde(tmp_path):
    spd = {
        "name": "speed",
        "status": "INCONCLUSIVE",
        "numbers": {
            "cells": [
                {"metric": "decode_tps", "limit_pct": 4.0},
                {"metric": "decode_tps", "limit_pct": 2.0},
            ]
        },
    }
    _run(tmp_path, "n1", "PASS", 10)
    _run(tmp_path, "n2", "FAIL", 20, [spd])
    _run(tmp_path, "n3", "INFRA_ERROR", 5)
    _run(tmp_path, "aa-1", "INCONCLUSIVE", 15)
    _run(tmp_path, "aa-2", "PASS", 10)
    s = sb.scoreboard(sb.load_runs(tmp_path))
    assert s["runs"] == 5 and s["overall"] == {
        "PASS": 2,
        "FAIL": 1,
        "INFRA": 1,
        "INCONCLUSIVE": 1,
    }
    assert s["decisive_rate"] == 3 / 5 and s["infra_rate"] == 1 / 5
    assert s["gpu_min_per_decisive"] == 20.0
    assert s["aa_runs"] == 2 and s["aa_false_alarm_rate"] == 0.5
    assert s["speed_mde_pct_median"] == {"decode_tps": 3.0}
    assert "A/A not green 50%" in sb.render(s)


def test_since_filters_and_empty_is_safe(tmp_path):
    _run(tmp_path, "old", "PASS", started=1.0)
    assert sb.load_runs(tmp_path, since=10.0) == []
    assert sb.scoreboard([])["decisive_rate"] is None


def test_paired_speed_aa_runs_and_same_commit_runs_count_as_aa():
    """The paired-speed A/A runs (verify2-aap*) and any same-commit same-settings run were not counted, so the A/A rate described the retired protocol."""
    same = {"commit": "abc"}
    assert sb.is_aa({"label": "verify2-aap3-27b", "base": same, "cand": same})
    assert sb.is_aa({"label": "q4r-x", "base": same, "cand": same, "stages": []})
    assert not sb.is_aa(
        {
            "label": "gspec-spec",
            "base": same,
            "cand": same,
            "stages": [{"name": "gspec_speed"}],
        }
    )
    assert not sb.is_aa(
        {"label": "x", "base": {"commit": "a"}, "cand": {"commit": "b"}}
    )
    # a candidate-only diagnostic (round_profile) has the same tree on both sides by construction and compares nothing: never an A/A
    assert not sb.is_aa(
        {
            "label": "modm-fn-dflash-profile",
            "suite": "round_profile",
            "base": same,
            "cand": same,
            "stages": [],
        }
    )
    s = sb.scoreboard(
        [
            {
                "label": "verify2-aap-fn",
                "overall": "FAIL",
                "stages": [{"name": "speed", "status": "FAIL"}],
                "base": same,
                "cand": same,
            }
        ]
    )
    assert s["aa_fail_runs"] == 1 and s["aa_by_stage"] == {"speed:FAIL": 1}


def test_aa_rate_excludes_runs_that_never_ran_and_operator_cancels(tmp_path):
    """2026-11-28: 77 A/A 'runs' = 24 never ran (17 refused duplicate labels at 0 GPU-min); the rate was diluted to 29%."""
    _run(tmp_path, "aa-1", "INCONCLUSIVE", 15)
    _run(tmp_path, "aa-2", "PASS", 10)
    _run(tmp_path, "aa-3", "FAIL", 10)
    _run(tmp_path, "aa-4", "PASS", 10)
    for i in range(6):
        _run(tmp_path, f"keeper-aa-dup{i}", "INFRA_ERROR", 0)
    _run(tmp_path, "aa-cancel", "CANCELLED", 0)
    s = sb.scoreboard(sb.load_runs(tmp_path))
    assert s["aa_runs"] == 4 and s["aa_never_ran"] == 6 and s["cancelled"] == 1
    assert s["aa_false_alarm_rate"] == 0.5 and s["aa_fail_rate"] == 0.25
    assert s["runs"] == 10 and "CANCELLED" not in s["overall"]
    assert "6 never ran" in sb.render(s)


def test_an_old_infra_run_that_was_an_operator_cancel_is_counted_as_one(tmp_path):
    d = tmp_path / "ab" / "old"
    d.mkdir(parents=True)
    (d / "verdict.json").write_text(
        json.dumps(
            {
                "label": "x",
                "overall": "INFRA_ERROR",
                "infra_error": "job 1 was cancelled by the operator (gpuq cancel)",
                "started": 1.0,
            }
        )
    )
    _run(tmp_path, "real", "PASS", 5)
    s = sb.scoreboard(sb.load_runs(tmp_path))
    assert s["cancelled"] == 1 and s["runs"] == 1 and s["infra_rate"] == 0


def test_a_warm_ttft_under_the_warm_floor_is_not_an_underpowered_cell():
    """fv2-aa-27b-1128: ttft_warm@1k was REFUSED as underpowered (recorded MDE +-3.0% against the 2% tolerance), but 3% of 13 ms is 0.4 ms, far under
    the 8 ms warm floor that decides such a cell ok. A warm cell wider than the floor in ms, and every other cell, still counts."""

    def run(metric, mde, base_ms):
        return {
            "started": 1,
            "model": "m",
            "stages": [
                {
                    "name": "speed",
                    "numbers": {
                        "pairs": [
                            {
                                "metric": metric,
                                "mde_pct": mde,
                                "n_pairs": 40,
                                "base_median": base_ms,
                            }
                        ]
                    },
                }
            ],
        }

    runs = (
        [run("ttft_warm@1k", 2.99, 13.0)] * 3
        + [run("ttft_warm@8k", 40.0, 30.0)] * 3
        + [run("ttft_prefix@8k", 2.8, 106.0)] * 3
    )
    hist = sb.cell_mde_history(runs, "m")
    assert "ttft_warm@1k" not in hist
    assert sb.underpowered(
        hist, ["ttft_warm@1k", "ttft_warm@8k", "ttft_prefix@8k"], 2.0
    ) == {"ttft_warm@8k": 40.0, "ttft_prefix@8k": 2.8}


def test_a_cell_that_ended_at_a_lower_pair_cap_is_judged_at_todays_cap():
    """The fresh A/A set was REFUSED on history: ttft_prefix@8k +-2.65% (27B), +-3.61% (Flash-Next), decode:prose +-2.56% (Flash-Next) came from runs that ended at the
    old 40 / 60-sample caps. The caps are 240 / 180 now: the recorded interval projects by sqrt(old cap / new cap). A cell that was decided, not capped, is taken as recorded."""

    def run(metric, mde, stopped, resident=True):
        return {
            "started": 1,
            "model": "m",
            "stages": [
                {
                    "name": "speed",
                    "numbers": {
                        "resident": resident,
                        "pairs": [
                            {
                                "metric": metric,
                                "mde_pct": mde,
                                "n_pairs": 40,
                                "stopped": stopped,
                            }
                        ],
                    },
                }
            ],
        }

    runs = (
        [run("ttft_prefix@8k", 3.61, "pair cap 40")] * 3
        + [run("decode:prose", 2.56, "pair cap 60", False)] * 3
        + [run("decode:code", 2.56, "decisive (ok) at 99% after 9 arm swaps", False)]
        * 3
    )
    hist = sb.cell_mde_history(runs, "m")
    assert sb.underpowered(
        hist, ["ttft_prefix@8k", "decode:prose", "decode:code"], 2.0
    ) == {"decode:code": 2.56}
    assert (
        round(hist["ttft_prefix@8k"][0], 2) == 1.47
        and round(hist["decode:prose"][0], 2) == 1.48
    )


def test_a_drifted_cell_is_no_evidence_of_what_the_protocol_can_resolve():
    run = {
        "started": 1,
        "model": "m",
        "stages": [
            {
                "name": "speed",
                "numbers": {
                    "pairs": [
                        {
                            "metric": "ttft_prefix@8k",
                            "mde_pct": 18.5,
                            "n_pairs": 12,
                            "stopped": "drift after 12 pairs: the number moves",
                        }
                    ]
                },
            }
        ],
    }
    assert "ttft_prefix@8k" not in sb.cell_mde_history([run], "m")
