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
    assert "A/A false alarms 50%" in sb.render(s)


def test_since_filters_and_empty_is_safe(tmp_path):
    _run(tmp_path, "old", "PASS", started=1.0)
    assert sb.load_runs(tmp_path, since=10.0) == []
    assert sb.scoreboard([])["decisive_rate"] is None
