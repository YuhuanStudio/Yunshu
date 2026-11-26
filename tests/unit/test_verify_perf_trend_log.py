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


def _git(repo, *args):
    import subprocess

    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
           "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"}
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True, env=env).stdout.strip()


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
        v["stages"] = [{"name": "speed", "status": "PASS"}]
        (res / "ab" / name / "verdict.json").write_text(json.dumps(v))
    assert trend.sync(repo, res) == ["rid-landed"]
    assert trend.sync(repo, res) == []  # once per run
    text = (repo / "docs/reports/PERF_TREND.md").read_text()
    assert "rid-landed" in text and "rid-never" not in text


def test_nightly_housekeeping_runs_the_sync(tmp_path, monkeypatch):
    from yunshu_verify import housekeeping, paths

    calls = []
    monkeypatch.setattr(housekeeping.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 0})())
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
        ("old", [{"name": "speed", "status": "PASS"}], time.time() - 40 * 86400),
        ("fresh", [{"name": "speed_long", "status": "FAIL"}], None),
    ):
        _run(res, name, cand=sha, ended=ended)
        vf = res / "ab" / name / "verdict.json"
        v = json.loads(vf.read_text())
        v["cand"] = {"key": sha, "commit": sha}
        v["stages"] = stages
        vf.write_text(json.dumps(v))
    assert trend.sync(repo, res) == ["rid-fresh"]
