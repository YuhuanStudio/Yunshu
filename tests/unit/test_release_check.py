"""Release orchestration contract, no GPU or live queue needed."""

import importlib.machinery
import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/dev/release_check"
loader = importlib.machinery.SourceFileLoader("release_check", str(SCRIPT))
spec = importlib.util.spec_from_loader(loader.name, loader)
rc = importlib.util.module_from_spec(spec)
loader.exec_module(rc)


def test_plan_pins_refs_and_keeps_benchmark_nonblocking(tmp_path):
    sha = "a" * 40
    commands = rc.plan(sha, tmp_path, tmp_path, "releng015")
    assert set(commands) == {"gate", "m3sweep", "agentcompat", "agentbench"}
    assert sha in commands["m3sweep"] and sha in commands["agentbench"]
    assert "--no-wait" in commands["agentbench"]
    assert (
        commands["agentbench"][commands["agentbench"].index("--priority") + 1] == "-3"
    )


def test_blocking_checks_run_ahead_of_research_jobs(tmp_path):
    """2026-11-10: the release gate at -1 waited 2 h behind p0/p1 research jobs; releases are cut
    every few days now, so the blocking checks default to 2 (agentbench stays -3)."""
    commands = rc.plan("a" * 40, tmp_path, tmp_path, "r")
    for name in ("gate", "agentcompat"):
        argv = commands[name]
        assert argv[argv.index("--priority") + 1] == "2", name
    # the m3 lane (m3run) has no queue priority: the sweep is `yunshu-verify m3sweep --commit SHA`
    assert Path(commands["m3sweep"][0]).name == "yunshu-verify"
    assert commands["m3sweep"][1:] == ["m3sweep", "--commit", "a" * 40]
    argv = rc.plan("a" * 40, tmp_path, tmp_path, "r", priority=0)["gate"]
    assert argv[argv.index("--priority") + 1] == "0"


def test_verdict_fails_closed(tmp_path):
    p = tmp_path / "verdict.json"
    assert rc.judge(0, p) == "FAIL"
    for value in (
        [],
        {},
        {"overall": "FAIL"},
        {"ok": False},
        {"overall": "FAIL", "ok": True},
    ):
        p.write_text(json.dumps(value))
        assert rc.judge(0, p) == "FAIL"
    for value in ({"overall": "PASS"}, {"verdict": "PASS"}, {"ok": True}):
        p.write_text(json.dumps(value))
        assert rc.judge(0, p) == "PASS"
        assert rc.judge(1, p) == "FAIL"


def test_dry_run_never_launches_checks(monkeypatch, capsys):
    monkeypatch.setattr(rc.subprocess, "check_output", lambda *a, **k: "a" * 40)

    def forbidden(*a, **k):
        raise AssertionError("dry run launched a check")

    monkeypatch.setattr(rc.subprocess, "run", forbidden)
    monkeypatch.setattr(rc.subprocess, "Popen", forbidden)
    assert rc.main(["main", "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "Release checklist" in output
    assert output.count("PLANNED") == 5


def test_ci_failure_submits_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(rc.subprocess, "check_output", lambda *a, **k: "a" * 40)

    class Failure:
        returncode = 1

    monkeypatch.setattr(rc.subprocess, "run", lambda *a, **k: Failure())
    monkeypatch.setattr(
        rc.subprocess,
        "Popen",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("submitted after CI failed")
        ),
    )
    assert rc.main(["--out", str(tmp_path)]) == 1
    result = json.loads((tmp_path / "verdict.json").read_text())
    assert result["checks"]["gate"]["status"] == "NOT_RUN"


def test_all_verifiers_start_before_wait(monkeypatch, tmp_path):
    sha = "a" * 40
    monkeypatch.setattr(rc.subprocess, "check_output", lambda *a, **k: sha)
    events = []

    class Process:
        returncode = 0

        def wait(self):
            assert events == ["start"] * 4
            return 1

    monkeypatch.setattr(rc.subprocess, "run", lambda *a, **k: Process())

    def launch(*a, **k):
        events.append("start")
        return Process()

    monkeypatch.setattr(rc.subprocess, "Popen", launch)
    assert rc.main(["--out", str(tmp_path)]) == 1
    assert events == ["start"] * 4


def test_missing_executable_still_reports_all_checks(monkeypatch, tmp_path):
    monkeypatch.setattr(rc.subprocess, "check_output", lambda *a, **k: "a" * 40)

    class Success:
        returncode = 0

    monkeypatch.setattr(rc.subprocess, "run", lambda *a, **k: Success())
    launches = []
    monkeypatch.setattr(rc.time, "time_ns", lambda: 123)

    def missing(cmd, **kwargs):
        launches.append(cmd)
        if "--label-prefix" in cmd:
            assert "-123-" in cmd[cmd.index("--label-prefix") + 1]
        raise FileNotFoundError("missing verifier")

    monkeypatch.setattr(rc.subprocess, "Popen", missing)
    assert rc.main(["--out", str(tmp_path)]) == 1
    assert len(launches) == 4
    checks = json.loads((tmp_path / "verdict.json").read_text())["checks"]
    assert checks["ci-local"]["status"] == "PASS"
    assert all(checks[n]["status"] == "FAIL" for n in checks if n != "ci-local")


def test_success_requires_artifacts_but_not_finished_agentbench(monkeypatch, tmp_path):
    sha = "a" * 40
    monkeypatch.setattr(rc.subprocess, "check_output", lambda *a, **k: sha)

    class Success:
        returncode = 0

        def wait(self):
            return 0

    monkeypatch.setattr(rc.subprocess, "run", lambda *a, **k: Success())

    def launch(cmd, **kwargs):
        name = Path(cmd[3]).name
        if name == "yunshu-verify" and cmd[4] == "m3sweep":
            path = tmp_path / "m3/verdict.json"
            kwargs["stdout"].write(f"m3sweep PASS ({path})\n")
        elif name == "yunshu-verify":
            path = tmp_path / "verify/gate" / f"gate-{sha[:12]}" / "verdict.json"
        elif name == "agentcompat":
            path = tmp_path / "agentcompat/verdict.json"
        else:
            kwargs["stdout"].write("collect later: agentbench --collect /bench/run\n")
            return Success()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"verdict": "PASS"}')
        return Success()

    monkeypatch.setattr(rc.subprocess, "Popen", launch)
    assert rc.main(["--out", str(tmp_path)]) == 0
    checks = json.loads((tmp_path / "verdict.json").read_text())["checks"]
    assert checks["agentbench"]["status"] == "PENDING"
    assert "--collect /bench/run" in checks["agentbench"]["evidence"]
    # Same SHA/output keeps the gate's successful stage evidence on a retry.
    assert rc.main(["--out", str(tmp_path)]) == 0


def test_ci_local_runs_through_gpuq(monkeypatch, tmp_path):
    """The unit suite uses the GPU: release_check's ci-local is a gpuq job, never a bare run
    beside timing jobs (2026-11-02)."""
    monkeypatch.setattr(rc.subprocess, "check_output", lambda *a, **k: "a" * 40)
    calls = []

    class Fail:
        returncode = 1

    def run(cmd, **kw):
        calls.append(cmd)
        return Fail()

    monkeypatch.setattr(rc.subprocess, "run", run)
    rc.main(["--out", str(tmp_path)])
    # subprocess.run is patched process-wide: under xdist another thread's call can land in ``calls`` too, so find
    # release_check's ci-local call by what it runs
    ci = [
        c
        for c in calls
        if isinstance(c, (list, tuple)) and str(c[-2]).endswith("scripts/dev/ci-local")
    ]
    assert len(ci) == 1
    assert str(ci[0][0]).endswith("scripts/dev/gpuq") and ci[0][1] == "run"


def _git(repo, *args):
    import subprocess

    return subprocess.check_output(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        text=True,
    ).strip()


def test_docs_only_commit_reuses_the_gpu_checks(tmp_path):
    """User 2026-11-10: a docs edit after a passing gate must not rerun the 2-hour GPU checks;
    a code edit must."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "python").mkdir()
    (repo / "python/a.py").write_text("x = 1\n")
    (repo / "README.md").write_text("old\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "c1")
    first = _git(repo, "rev-parse", "HEAD")
    root = tmp_path / "checks"
    (root / first).mkdir(parents=True)
    checks = {
        "ci-local": {"status": "PASS"},
        "gate": {"status": "PASS", "evidence": "g"},
        "m3sweep": {"status": "FAIL"},
        "agentcompat": {"status": "PASS", "evidence": "a"},
    }
    (root / first / "verdict.json").write_text(
        json.dumps({"commit": first, "overall": "FAIL", "checks": checks})
    )
    (repo / "README.md").write_text("new\n")
    (repo / "docs").mkdir()
    (repo / "docs/guide.md").write_text("x\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "docs")
    docs = _git(repo, "rev-parse", "HEAD")
    assert rc.code_identity(docs, repo) == rc.code_identity(first, repo)
    got = rc.reusable_passes(rc.code_identity(docs, repo), docs, root, repo)
    assert set(got) == {"gate", "agentcompat"}  # a failed check is never reused
    assert got["gate"]["reused_from"] == first
    (repo / "python/a.py").write_text("x = 2\n")
    _git(repo, "commit", "-qam", "code")
    code = _git(repo, "rev-parse", "HEAD")
    assert rc.code_identity(code, repo) != rc.code_identity(first, repo)
    assert rc.reusable_passes(rc.code_identity(code, repo), code, root, repo) == {}


def test_dev_release_runs_ci_local_only(monkeypatch, tmp_path):
    """User 2026-11-10: a dev release (every push between patch releases) must not run the full
    gate / M3 / agentcompat flow."""
    monkeypatch.setattr(rc.subprocess, "check_output", lambda *a, **k: "a" * 40)
    calls = []

    class Ok:
        returncode = 0

    def run(cmd, *a, **k):
        calls.append(cmd)
        return Ok()

    monkeypatch.setattr(rc.subprocess, "run", run)
    monkeypatch.setattr(
        rc.subprocess,
        "Popen",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("dev release launched a GPU check")
        ),
    )
    assert rc.main(["--dev", "--out", str(tmp_path)]) == 0
    # subprocess.run is patched process-wide: another thread in this xdist worker may call it too, so judge this
    # script's calls by what they run
    mine = [" ".join(map(str, c)) for c in calls if isinstance(c, (list, tuple))]
    assert sum("ci-local" in c for c in mine) == 1
    assert not any(
        w in c for c in mine for w in ("yunshu-verify", "agentcompat", "m3sweep")
    )


def test_waivers_are_listed_and_a_waived_pass_is_not_reused(tmp_path, capsys):
    waived = [{"name": "long", "by": "lead", "reason": "no calibration"}]
    gate_verdict = tmp_path / "gate.json"
    gate_verdict.write_text(json.dumps({"overall": "PASS", "waived": waived}))
    assert rc.waivers(gate_verdict) == waived
    assert rc.judge(0, gate_verdict) == "PASS"
    rows = {
        n: {"status": "PASS"}
        for n in ("ci-local", "gate", "m3sweep", "agentcompat", "agentbench")
    }
    rows["gate"]["waived"] = waived
    rc.checklist(rows)
    assert "WAIVED long by lead: no calibration" in capsys.readouterr().out
    old = tmp_path / "releases" / "a" / "verdict.json"
    old.parent.mkdir(parents=True)
    old.write_text(
        json.dumps({"commit": "a" * 40, "code_identity": "i", "checks": rows})
    )
    found = rc.reusable_passes("i", "b" * 40, root=tmp_path / "releases")
    assert "gate" not in found and "m3sweep" in found
