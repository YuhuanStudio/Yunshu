"""M18: per-series history from A/B verdicts and its regression check (T0)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import trend  # noqa: E402


def verdict(run, ts, base, cand, bm, cm, cand_env=None, unit="tok/s"):
    return {
        "run_id": run,
        "started": ts,
        "overall": "PASS",
        "model": "m",
        "env": {},
        "base_env": {},
        "cand_env": cand_env or {},
        "base": {"commit": base},
        "cand": {"commit": cand},
        "stages": [
            {
                "name": "speed",
                "numbers": {
                    "pairs": [
                        {
                            "metric": "decode:prose",
                            "unit": unit,
                            "base_median": bm,
                            "cand_median": cm,
                        }
                    ]
                },
            }
        ],
    }


def store(tmp_path, vs):
    for v in vs:
        d = tmp_path / "ab" / v["run_id"]
        d.mkdir(parents=True)
        (d / "verdict.json").write_text(json.dumps(v))
    return tmp_path


def test_collect_makes_series_per_env_and_dedupes(tmp_path):
    vs = [
        verdict("r1", 1, "a", "b", 60, 61),
        verdict("r2", 2, "b", "c", 61, 60, cand_env={"K": "3"}),
    ]
    rows = trend.collect(store(tmp_path, vs))
    assert len(rows) == 4
    keys = {k[2] for k in trend.series(rows)}
    assert len(keys) == 2  # the env arm is its own series


def test_two_consecutive_low_decode_values_are_a_regression_and_one_is_a_watch():
    def mk(vals):
        return [
            {"value": v, "unit": "tok/s", "commit": f"c{i}"} for i, v in enumerate(vals)
        ]

    base = [60, 61, 60, 59, 60, 61, 60]
    assert trend.check_series(mk(base + [50, 49]))["status"] == "REGRESSION"
    assert trend.check_series(mk(base + [60, 49]))["status"] == "WATCH"
    assert trend.check_series(mk(base + [60, 60]))["status"] == "OK"
    assert trend.check_series(mk([60, 59]))["status"] == "INSUFFICIENT"


def test_history_command_writes_files(tmp_path, capsys):
    vs = [verdict(f"r{i}", i, "a", f"c{i}", 60, 60 + (i % 2)) for i in range(1, 10)]
    root = store(tmp_path, vs)
    assert trend.main(["history", "--results", str(root), "--min-n", "5"]) == 0
    assert (root / "trend" / "history.jsonl").exists() and (
        root / "trend" / "status.json"
    ).exists()
    assert "series" in capsys.readouterr().out


def test_ab_probe_reads_the_overall_key_of_verdict_json(tmp_path, monkeypatch):
    """The first live bisect: verdict.json has `overall`, the probe read `verdict` and could never decide."""
    calls = []

    class R:
        def __init__(self, out="", rc=0):
            self.stdout, self.returncode = out, rc

    def fake_run(cmd, **kw):
        calls.append(cmd)
        if "ab-wait" in cmd:
            return R()
        return R(f"detached pid 1; run dir {tmp_path}\n")

    monkeypatch.setattr(trend.subprocess, "run", fake_run)
    for overall, bad in (("PASS", False), ("FAIL", True)):
        (tmp_path / "verdict.json").write_text(json.dumps({"overall": overall}))
        assert (
            trend.ab_probe("g", "m", "speed", "l", extra=["--no-refequiv"])("c0ffee00")
            is bad
        )
    assert "--no-refequiv" in calls[0]
    (tmp_path / "verdict.json").write_text(json.dumps({"overall": "INCONCLUSIVE"}))
    import pytest

    with pytest.raises(RuntimeError, match="not decisive"):
        trend.ab_probe("g", "m", "speed", "l")("c0ffee00")


def test_ab_probe_without_a_verdict_names_the_reason_from_ab_log(tmp_path, monkeypatch):
    """The first live bisect crashed with FileNotFoundError when `ab` refused a pre-MLX-pin commit (the reason was in ab.log)."""
    import pytest

    class R:
        returncode, stdout = 0, f"detached pid 1; run dir {tmp_path}\n"

    monkeypatch.setattr(trend.subprocess, "run", lambda cmd, **kw: R())
    (tmp_path / "ab.log").write_text("REFUSED: base predates the MLX main pin")
    with pytest.raises(RuntimeError, match="REFUSED: base predates"):
        trend.ab_probe("g", "m", "speed", "l")("c0ffee00")


def test_a_series_never_spans_the_mlx_pin_era(tmp_path):
    pin = trend.ERAS[0][0]
    vs = [
        verdict("r1", pin - 100, "a", "b", 60, 60),
        verdict("r2", pin + 100, "b", "c", 50, 50),
    ]
    rows = trend.collect(store(tmp_path, vs))
    assert {r["era"] for r in rows} == {"pre-pin", trend.ERAS[0][1]}
    assert (
        all(len(rs) <= 2 for rs in trend.series(rows).values())
        and len(trend.series(rows)) == 2
    )
