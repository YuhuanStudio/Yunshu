"""yunshu_verify.perf_trend_log: decided A/B verdicts are appended to PERF_TREND.md once (MS-151)."""

from __future__ import annotations

import json
import time

from yunshu_verify import perf_trend_log as trend

CELL = {
    "metric": "decode_tps_code",
    "base_median": 70.0,
    "cand_median": 66.5,
    "delta_pct": -5.0,
    "noise_pct": 1.2,
    "n": 3,
    "verdict": "regression",
}
FLAT = {
    "metric": "ttft_cold_s@2753",
    "base_median": 0.75,
    "cand_median": 0.749,
    "delta_pct": -0.1,
    "noise_pct": 0.3,
    "n": 3,
    "verdict": "neutral",
}
PAIR = {
    "metric": "conc_decode:2",
    "base_median": 39.8,
    "cand_median": 39.9,
    "delta_pct": 0.3,
    "ci_pct": [-0.2, 0.8],
    "n_pairs": 12,
    "unit": "tok/s",
    "verdict": "ok",
}


def _stage(name="speed", status="PASS", cells=(FLAT,), reasons=(), pairs=()):
    return {
        "name": name,
        "status": status,
        "reasons": list(reasons),
        "numbers": {"cells": list(cells), "pairs": list(pairs)},
    }


def _run(
    results, name, overall="PASS", base="aaa", cand="bbb", ended=None, stages=None
):
    d = results / "ab" / name
    d.mkdir(parents=True)
    v = {
        "label": name,
        "run_id": f"rid-{name}",
        "overall": overall,
        "model": "m",
        "suite": "speed",
        "rounds": 3,
        "base": {"key": base, "commit": base},
        "cand": {"key": cand, "commit": cand},
        "ended": ended or time.time(),
        "stages": stages if stages is not None else [_stage(cells=(CELL, FLAT))],
    }
    (d / "verdict.json").write_text(json.dumps(v))


def test_only_decided_ab_runs_qualify(tmp_path):
    _run(tmp_path, "ok")
    _run(tmp_path, "fail", overall="FAIL")
    _run(tmp_path, "aa", base="same", cand="same")
    _run(tmp_path, "inc", overall="INCONCLUSIVE")
    _run(tmp_path, "infra", overall="INFRA_ERROR")
    got = {v["label"] for v, _ in trend.candidates(tmp_path)}
    assert got == {"ok", "fail"}


def test_runs_without_a_real_measured_verdict_are_skipped(tmp_path):
    stops = "base ab_speed_followup: the follow-up stopped after 48 tokens (< 64): no decode rate can be measured"
    cases = {
        "harness-stop": [_stage(status="FAIL", cells=(), reasons=[stops])],
        "harness-with-cells": [_stage(status="FAIL", reasons=[stops])],
        "model-load-failed": [
            {
                "name": "speed",
                "status": "INFRA",
                "reasons": ["model load failed"],
                "numbers": {},
            }
        ],
        "not-run": [
            {"name": "speed", "status": "NOT_RUN", "reasons": [], "numbers": {}}
        ],
        "underpowered": [_stage(status="INCONCLUSIVE")],
        "missing-cells": [
            _stage(
                status="FAIL",
                reasons=["missing ttft_cold_s@1341: 0 base / 0 cand rounds"],
            )
        ],
        "drift": [
            _stage(
                status="FAIL",
                reasons=[
                    "DRIFT ttft_warm@2k: base arm +9% from the earlier to the later repeats"
                ],
            )
        ],
        "no-spec-counters": [
            _stage(
                "gspec_speed",
                "FAIL",
                reasons=["copy_code: no speculation counters in the response"],
            )
        ],
        "probe-only": [
            {"name": "kld", "status": "FAIL", "reasons": ["kld 0.3"], "numbers": {}}
        ],
        "identity-only": [
            {"name": "identity", "status": "PASS", "reasons": [], "numbers": {}}
        ],
        "inconclusive-cells": [
            _stage(
                cells=(
                    {**FLAT, "verdict": "inconclusive"},
                    {**FLAT, "verdict": "drift"},
                )
            )
        ],
        "no-numbers": [_stage(cells=({"metric": "x", "verdict": "neutral"},))],
    }
    for name, stages in cases.items():
        _run(tmp_path, name, overall="FAIL", stages=stages)
    _run(tmp_path, "good", stages=[_stage(cells=(CELL, FLAT))])
    assert [v["label"] for v, _ in trend.candidates(tmp_path)] == ["good"]


def test_entry_is_compact_and_carries_the_numbers(tmp_path):
    _run(
        tmp_path,
        "g",
        stages=[
            _stage(cells=(CELL, FLAT, {**FLAT, "metric": "ttft_warm_s@2753"})),
            _stage("conc", cells=(), pairs=(PAIR,)),
        ],
    )
    ((v, text),) = trend.candidates(tmp_path)
    assert (
        "(speed PASS, conc PASS)" in text
        and "base aaa -> cand bbb" in text
        and "rid-g" in text
    )
    assert (
        "| speed | decode_tps_code | 70 | 66.5 | -5.0% | noise 1.2%, n=3 | not known | regression |"
        in text
    )
    assert (
        "| conc | conc_decode:2 | 39.8 | 39.9 | +0.3% | CI [-0.2, 0.8]%, 12 pairs | not known | ok |"
        in text
    )
    assert (
        "2 more cells not flagged (largest |delta| 0.1% in ttft_cold_s@2753, its noise 0.3%, n=3)"
        in text
        and "| speed | ttft_cold_s@2753" not in text
    )
    assert text.count("\n") < 20


def test_flat_run_still_shows_its_largest_moves(tmp_path):
    cells = tuple({**FLAT, "metric": f"m{i}", "delta_pct": float(i)} for i in range(6))
    _run(tmp_path, "flat", stages=[_stage(cells=cells)])
    ((_, text),) = trend.candidates(tmp_path)
    assert (
        "| m5 |" in text
        and "| m3 |" in text
        and "| m0 |" not in text
        and "3 more cells not flagged" in text
    )


def test_append_is_idempotent_and_keeps_older_text(tmp_path):
    _run(tmp_path, "ok")
    log = tmp_path / "PERF_TREND.md"
    log.write_text("# Trend\n\nold entry\n")
    assert trend.main(["append", "--results", str(tmp_path), "--log", str(log)]) == 0
    first = log.read_text()
    assert first.startswith("# Trend\n\nold entry\n")
    assert "decode_tps_code" in first and "<!-- yv-run: rid-ok -->" in first
    trend.main(["append", "--results", str(tmp_path), "--log", str(log)])
    assert log.read_text() == first


def test_since_and_label_filter(tmp_path):
    _run(tmp_path, "old", ended=time.mktime((2026, 11, 1, 12, 0, 0, 0, 0, -1)))
    _run(tmp_path, "new", ended=time.mktime((2026, 11, 20, 12, 0, 0, 0, 0, -1)))
    assert [v["label"] for v, _ in trend.candidates(tmp_path, since="20261110")] == [
        "new"
    ]
    assert [v["label"] for v, _ in trend.candidates(tmp_path, label="ol")] == ["old"]


def test_plan_prints_have_and_new(tmp_path, capsys):
    _run(tmp_path, "ok")
    log = tmp_path / "L.md"
    trend.main(["plan", "--results", str(tmp_path), "--log", str(log)])
    assert capsys.readouterr().out.startswith("new")
    trend.main(["append", "--results", str(tmp_path), "--log", str(log)])
    trend.main(["plan", "--results", str(tmp_path), "--log", str(log)])
    assert capsys.readouterr().out.splitlines()[-1].startswith("have")


def _git(repo, *args):
    import subprocess

    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@t",
        "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
    }
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True, env=env
    ).stdout.strip()


def test_sync_appends_only_verdicts_whose_candidate_is_on_main(tmp_path):
    repo = tmp_path / "r"
    (repo / "docs/reports").mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    (repo / "docs/reports/PERF_TREND.md").write_text("# Trend\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "a")
    merged = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-b", "side")
    (repo / "x").write_text("x")
    _git(repo, "add", "x")
    _git(repo, "commit", "-q", "-m", "b")
    unmerged = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    res = tmp_path / "res"
    for name, sha in (("landed", merged), ("never", unmerged)):
        _run(res, name, cand=sha)
        v = json.loads((res / "ab" / name / "verdict.json").read_text())
        v["cand"] = {"key": sha, "commit": sha}
        v["stages"] = [_stage()]
        (res / "ab" / name / "verdict.json").write_text(json.dumps(v))
    assert trend.sync(repo, res) == ["rid-landed"]
    assert trend.sync(repo, res) == []  # once per run
    text = (repo / "docs/reports/PERF_TREND.md").read_text()
    assert "rid-landed" in text and "rid-never" not in text


def test_nightly_housekeeping_runs_the_sync(tmp_path, monkeypatch):
    from yunshu_verify import housekeeping, paths

    calls = []
    monkeypatch.setattr(
        housekeeping.subprocess,
        "run",
        lambda *a, **k: type("R", (), {"returncode": 0})(),
    )
    monkeypatch.setattr(housekeeping, "sweep_branches", lambda *a, **k: [])
    monkeypatch.setattr(trend, "sync", lambda repo: calls.append(repo) or [])
    housekeeping.run(apply=False)
    assert calls == []
    housekeeping.run(apply=True)
    assert [str(c) for c in calls] == [str(paths.MAIN_CHECKOUT)]


def test_sync_skips_non_perf_verdicts_and_old_ones(tmp_path):
    repo = tmp_path / "r"
    (repo / "docs/reports").mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    (repo / "docs/reports/PERF_TREND.md").write_text("# Trend\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "a")
    sha = _git(repo, "rev-parse", "HEAD")
    res = tmp_path / "res"
    for name, stages, ended in (
        ("ident", [{"name": "identity", "status": "PASS"}], None),
        ("old", [_stage()], time.time() - 40 * 86400),
        ("fresh", [_stage("speed_long", "FAIL", cells=(CELL,))], None),
    ):
        _run(res, name, cand=sha, ended=ended)
        vf = res / "ab" / name / "verdict.json"
        v = json.loads(vf.read_text())
        v["cand"] = {"key": sha, "commit": sha}
        v["stages"] = stages
        vf.write_text(json.dumps(v))
    assert trend.sync(repo, res) == ["rid-fresh"]
