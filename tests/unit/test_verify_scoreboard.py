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
        json.dumps({"label": "x", "overall": "INFRA_ERROR", "infra_error": "job 1 was cancelled by the operator (gpuq cancel)", "started": 1.0})
    )
    _run(tmp_path, "real", "PASS", 5)
    s = sb.scoreboard(sb.load_runs(tmp_path))
    assert s["cancelled"] == 1 and s["runs"] == 1 and s["infra_rate"] == 0
