"""yunshu_verify.perf_trend_log: decided A/B verdicts are appended to PERF_TREND.md once (MS-151)."""

from __future__ import annotations

import json
import time

from yunshu_verify import perf_trend_log as trend

BLOCK = "verify x: base aaa vs cand bbb on m, suite speed -> PASS\n  speed: PASS - decode:prose +0.1%"


def _run(results, name, overall="PASS", base="aaa", cand="bbb", ended=None):
    d = results / "ab" / name
    d.mkdir(parents=True)
    v = {
        "label": name,
        "run_id": f"rid-{name}",
        "overall": overall,
        "base": {"key": base},
        "cand": {"key": cand},
        "ended": ended or time.time(),
    }
    (d / "verdict.json").write_text(json.dumps(v))
    (d / "verdict.md").write_text(f"# x\n\n## PERF_TREND block\n\n```\n{BLOCK}\n```\n")


def test_only_decided_ab_runs_qualify(tmp_path):
    _run(tmp_path, "ok")
    _run(tmp_path, "fail", overall="FAIL")
    _run(tmp_path, "aa", base="same", cand="same")
    _run(tmp_path, "inc", overall="INCONCLUSIVE")
    _run(tmp_path, "infra", overall="INFRA_ERROR")
    got = {v["label"] for v, _ in trend.candidates(tmp_path)}
    assert got == {"ok", "fail"}


def test_append_is_idempotent_and_keeps_older_text(tmp_path):
    _run(tmp_path, "ok")
    log = tmp_path / "PERF_TREND.md"
    log.write_text("# Trend\n\nold entry\n")
    assert trend.main(["append", "--results", str(tmp_path), "--log", str(log)]) == 0
    first = log.read_text()
    assert first.startswith("# Trend\n\nold entry\n")
    assert BLOCK in first and "<!-- yv-run: rid-ok -->" in first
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
