"""M22: generated MODEL_SUPPORT table and version comparison from the A/B verdicts."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import receipts  # noqa: E402


def verdict(model, started, base, cand, stages, run="r"):
    return {
        "model": model,
        "run_id": f"{run}{started}",
        "started": started,
        "base": {"commit": base * 12},
        "cand": {"commit": cand * 12},
        "stages": stages,
    }


def speed(metric, unit, b, c):
    return {
        "name": "speed",
        "status": "PASS",
        "numbers": {
            "pairs": [
                {"metric": metric, "unit": unit, "base_median": b, "cand_median": c}
            ]
        },
    }


VS = [
    verdict(
        "m1",
        1,
        "a",
        "b",
        [
            {"name": "identity", "status": "PASS"},
            speed("decode:prose", "tok/s", 80, 82),
        ],
    ),
    verdict(
        "m1",
        2,
        "b",
        "c",
        [
            {"name": "identity", "status": "FAIL"},
            {"name": "apc", "status": "INFRA"},
            speed("decode:prose", "tok/s", 82, 90),
            speed("ttft_cold@1k", "ms", 100, 110),
        ],
    ),
]


def test_model_support_shows_newest_result_and_not_run_for_a_model_without_a_verdict():
    t = receipts.model_support(VS, ["m1", "m2"])
    rows = {r.split("|")[1].strip(): r for r in t.splitlines()[2:]}
    assert "FAIL @ccccccccc" in rows["m1"], (
        "the newest identity result replaces the old one"
    )
    assert "NOT_RUN" in rows["m2"] and rows["m2"].count("NOT_RUN") == 2
    assert "apc" not in t.splitlines()[0]


def test_an_infra_stage_never_replaces_a_real_result_and_is_not_a_column_value():
    got = receipts.latest_by_stage(VS)
    assert "apc" not in got["m1"]


def test_compare_reports_change_direction_and_a_one_sided_metric_as_a_gap():
    t = receipts.compare(VS, "bbbbbbbbb", "ccccccccc")
    assert "| m1 | decode:prose | 82 | 90 | +9.8% | yes |" in t
    assert "ttft_cold@1k" in t and "| - | - |" not in t.split("decode:prose")[0]
    t2 = receipts.compare(VS, "aaaaaaaaa", "ccccccccc")
    assert "| m1 | decode:prose | 80 | 90 | +12.5% | yes |" in t2
    assert "| m1 | ttft_cold@1k | - | 110 | - | - |" in t2
    worse = receipts.compare(
        [verdict("m", 3, "a", "b", [speed("ttft_warm@1k", "ms", 10, 12)])],
        "aaaaaaaaa",
        "bbbbbbbbb",
    )
    assert "+20.0% | no |" in worse


def test_verdicts_skips_unreadable_and_modelless_files(tmp_path):
    (tmp_path / "ab" / "ok").mkdir(parents=True)
    (tmp_path / "ab" / "bad").mkdir()
    (tmp_path / "ab" / "none").mkdir()
    (tmp_path / "ab" / "ok" / "verdict.json").write_text(json.dumps(VS[0]))
    (tmp_path / "ab" / "bad" / "verdict.json").write_text("{not json")
    (tmp_path / "ab" / "none" / "verdict.json").write_text(json.dumps({"stages": []}))
    assert [v["run_id"] for v in receipts.verdicts(tmp_path)] == ["r1"]
