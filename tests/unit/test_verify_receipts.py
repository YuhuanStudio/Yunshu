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


def _acc_verdict(label, model, kld_ref=None, continuous=None, status="PASS"):
    stages = []
    if kld_ref:
        stages.append(
            {"name": "kld_ref", "status": status, "numbers": {"base_vs_cand": kld_ref}}
        )
    if continuous:
        stages.append(
            {"name": "kld", "status": status, "numbers": {"continuous": continuous}}
        )
    return {
        "label": label,
        "run_id": label + "-id",
        "model": model,
        "cand": {"commit": "abcdef0123456"},
        "stages": stages,
    }


def test_accuracy_is_one_row_per_investigation_and_stage_from_the_stored_numbers():
    from yunshu_verify import receipts

    vs = [
        _acc_verdict(
            "fn-a",
            "m1",
            kld_ref={
                "kld_mean": 0.0123,
                "kld_p99": 0.5,
                "top1": 0.97,
                "delta_ppl": -0.2,
            },
        ),
        _acc_verdict(
            "fn-b",
            "m1",
            continuous={
                "code": {"kld_mean": 0.1, "top1_agree": 1.0},
                "facts": {"kld_mean": 0.3, "top1_agree": 0.9},
            },
        ),
        _acc_verdict("other", "m2", kld_ref={"kld_mean": 1.0}),
        {
            "label": "noacc",
            "model": "m1",
            "cand": {},
            "stages": [{"name": "speed", "status": "PASS"}],
        },
    ]
    rows = receipts.accuracy_rows(vs, "m1")
    assert [(r["investigation"], r["stage"]) for r in rows] == [
        ("fn-a", "kld_ref"),
        ("fn-b", "kld"),
    ]
    assert (
        rows[0]["kld_mean"] == 0.0123
        and rows[0]["top1"] == 0.97
        and rows[0]["commit"] == "abcdef012"
    )
    # mean of the corpus means, worst top-1
    assert abs(rows[1]["kld_mean"] - 0.2) < 1e-9 and rows[1]["top1"] == 0.9
    table = receipts.accuracy(vs, "m1")
    assert (
        "| fn-a | m1 | abcdef012 | kld_ref | PASS | 0.0123 | 0.500 | 0.970 | -0.20 |"
        in table
        and "noacc" not in table
    )
    assert receipts.accuracy([], None).startswith("no accuracy stage")


def test_an_infra_stage_has_no_accuracy_row():
    from yunshu_verify import receipts

    assert (
        receipts.accuracy_rows(
            [_acc_verdict("x", "m", kld_ref={"kld_mean": 0.1}, status="INFRA")]
        )
        == []
    )


def test_family_support_is_the_worst_status_per_family_and_stage():
    from yunshu_verify import receipts

    def v(model, **st):
        return {
            "model": model,
            "started": 1,
            "cand": {"commit": "c"},
            "stages": [{"name": n, "status": s} for n, s in st.items()],
        }

    cat = [
        {"id": "a1", "family": "fam_a"},
        {"id": "a2", "family": "fam_a"},
        {"id": "b1", "family": "fam_b"},
        {"id": "z", "family": "fam_z"},
    ]
    table = receipts.family_support(
        [
            v("a1", identity="PASS", speed="PASS"),
            v("a2", identity="FAIL"),
            v("b1", identity="PASS"),
        ],
        cat,
    )
    # the failing model decides the family; 1 of 2 ran speed
    assert "| fam_a | 2 | FAIL (2/2) | PASS (1/2) |" in table
    assert "| fam_b | 1 | PASS (1/1) | - |" in table
    assert "| fam_z | 1 | NOT_RUN | NOT_RUN |" in table
