import importlib.util
import os
import select
import subprocess
import sys
import time
from pathlib import Path

import pytest

from yunshu_verify import paths as _vpaths

DEV = Path(__file__).resolve().parents[2] / "scripts/dev"
sys.path.insert(0, str(DEV))
spec = importlib.util.spec_from_file_location(
    "gpuq_preflight", DEV / "gpuq_preflight.py"
)
pf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pf)

PY = sys.executable
# Not /bin/sleep: macOS hides the environment of platform binaries; leftovers are Python servers.
SLEEPER = [PY, "-c", "import time; print('ready', flush=True); time.sleep(30)"]


def test_preflight_catches_jobs_that_cannot_succeed(tmp_path):
    good = tmp_path / "good.py"
    good.write_text("print(1)\n")
    bad = tmp_path / "bad.py"
    # The compiler (not the parser) rejects this one: it failed a real job.
    bad.write_text("X = 1\ndef f():\n    print(X)\n    global X\n")
    env = dict(os.environ)
    cwd = str(tmp_path)
    assert pf.preflight([PY, str(good)], cwd, env) == []
    assert pf.preflight(["env", "A=1", PY, "good.py", "--x"], cwd, env) == []
    assert "bad.py" in pf.preflight([PY, "bad.py"], cwd, env)[0]
    assert "does not exist" in pf.preflight([PY, "missing.py"], cwd, env)[0]
    assert "module not found" in pf.preflight([PY, "-m", "no_such_mod_x"], cwd, env)[0]
    assert pf.preflight([PY, "-m", "json.tool"], cwd, env) == []
    assert (
        "model path"
        in pf.preflight(
            [PY, "good.py", "--model", f"{_vpaths.MODELS_PRIMARY}/none/x"], cwd, env
        )[0]
    )
    assert pf.preflight(["true"], cwd, env) == []
    assert (
        "worktree does not exist"
        in pf.preflight(["true"], str(tmp_path / "gone"), env)[0]
    )


def test_module_found_through_job_pythonpath(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mymod_x.py").write_text("")
    cmd = ["env", "PYTHONPATH=pkg", PY, "-m", "mymod_x"]
    assert pf.preflight(cmd, str(tmp_path), dict(os.environ)) == []


def test_kind_drops_worker_and_counters():
    assert pf.kind("wide8-quality200-1") == {"quality200"}
    assert pf.kind("prefill6-readme-http32k-r3-0800") == {"readme", "http32k"}
    assert pf.kind("memab-27b-r2") == frozenset()


def test_timeout_learned_from_same_kind():
    now = 1_000_000.0
    hist = [
        dict(
            id="a",
            label="wide6-production-quality200-20",
            state="done",
            started=now - 3000,
            ended=now - 1800,
            pauses=[],
        ),
        dict(
            id="b",
            label="wide6-api-small-r0",
            state="done",
            started=now - 600,
            ended=now - 500,
        ),
    ]
    t, note = pf.learned_timeout("wide8-quality200-1", 20 * 60, hist, now)
    assert t == 31 * 60 and "a ran 20.0 min" in note
    assert pf.learned_timeout("wide8-quality200-1", 60 * 60, hist, now) == (3600, None)
    assert pf.learned_timeout("wide8-new-thing", 1200, hist, now) == (1200, None)


def test_reap_kills_only_this_jobs_leftovers(tmp_path):
    rc = str(tmp_path / "j1.rc")
    other = str(tmp_path / "j2.rc")
    mine = subprocess.Popen(
        SLEEPER, env={**os.environ, "GPUQ_RC": rc}, stdout=subprocess.PIPE
    )
    theirs = subprocess.Popen(
        SLEEPER, env={**os.environ, "GPUQ_RC": other}, stdout=subprocess.PIPE
    )
    try:
        for p in (mine, theirs):  # readiness, bounded: both interpreters are running
            ready, _, _ = select.select([p.stdout], [], [], 60)
            assert ready and p.stdout.readline().strip() == b"ready"
        assert pf.reap(rc, grace_s=5) == [mine.pid]
        mine.wait(5)
        # negative window only: a wrongly killed `theirs` would fail below
        time.sleep(0.1)
        assert theirs.poll() is None
    finally:
        for p in (mine, theirs):
            p.kill()
            p.wait()
            p.stdout.close()


def test_timeout_is_not_learned_from_unrelated_jobs():
    now = 1_000_000.0
    hist = [
        dict(
            id="g",
            label="gate-012-final",
            state="done",
            started=now - 9500,
            ended=now - 100,
        )
    ]
    assert pf.kind("memory1-final-identity-cand.default-a1-814b") == {
        "identity",
        "cand.default",
    }
    assert pf.learned_timeout(
        "memory1-final-identity-cand.default-a1-814b", 900, hist, now
    ) == (900, None)


def test_finished_runs_outrank_timed_out_ones():
    now = 1_000_000.0
    hist = [
        dict(
            id="slow",
            label="wide8-quality200-2",
            state="timeout",
            started=now - 2800,
            ended=now - 100,
        ),
        dict(
            id="ok",
            label="prefill7-quality200",
            state="done",
            started=now - 460,
            ended=now - 100,
        ),
    ]
    t, note = pf.learned_timeout("wide8-quality200-3", 300, hist, now)
    assert t == 10 * 60 and "ok ran 6.0 min" in note
    assert pf.learned_timeout("wide8-quality200-3", 300, hist[:1], now)[0] > 60 * 60


def test_ensure_out_dirs_creates_missing_parent(tmp_path):
    cmd = [
        "python",
        "x.py",
        "--out",
        "runs/a/b.jsonl",
        "--output=c/d.json",
        "--out-dir",
        "e",
    ]
    made = pf.ensure_out_dirs(cmd, str(tmp_path))
    assert (tmp_path / "runs/a").is_dir() and (tmp_path / "c").is_dir()
    assert (tmp_path / "e").is_dir() and len(made) == 3
    assert pf.ensure_out_dirs(cmd, str(tmp_path)) == []  # nothing left to make


def test_ensure_out_dirs_skips_shell_variables(tmp_path):
    assert pf.ensure_out_dirs(["x", "--out", "$D/f"], str(tmp_path)) == []


def test_missing_worktree_is_named_with_its_fix(tmp_path):
    """A removed or never-created worktree fails at submit with the command that creates it."""
    gone = str(tmp_path / "wt-anenative2")
    problems = pf.preflight([PY, "-c", "pass"], gone, dict(os.environ))
    assert problems and "worktree does not exist" in problems[0]
    assert "git -C <main checkout> worktree add" in problems[0]
    assert pf.worktree_problems(gone) == problems
    assert pf.worktree_problems(str(tmp_path)) == []


def test_precheck_runs_before_queueing_and_refuses(tmp_path, monkeypatch):
    """--precheck runs CPU-only in the submitter; a failure queues nothing and says so."""
    import importlib

    import gpuq

    monkeypatch.setenv("GPUQ_DIR", str(tmp_path / "q"))
    monkeypatch.setenv("GPUQ_NO_PREFLIGHT", "1")
    q = importlib.reload(gpuq)
    q.paths.jobs.mkdir(parents=True)
    q.paths.logs.mkdir(parents=True)
    monkeypatch.setattr(q, "_ensure_daemon", lambda: None)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="precheck failed.*nothing was queued"):
        q.submit(["true"], "pc-bad", 1, 0, precheck="echo 'ruff check FAIL'; exit 3")
    assert not list(q.paths.jobs.glob("*.json"))
    jid = q.submit(["true"], "pc-ok", 1, 0, precheck="exit 0")
    assert (q.paths.jobs / (jid + ".json")).exists()


def test_pytest_missing_path_is_refused_at_submit(tmp_path):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "dev"))
    import gpuq_preflight as gp

    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "ok.py").write_text("")
    cmd = ["python", "-m", "pytest", "-q", "tests/ok.py::test_a", "tests/missing.py"]
    probs = gp.pytest_problems(cmd, str(tmp_path))
    assert len(probs) == 1 and "missing.py" in probs[0]
    assert (
        gp.pytest_problems(["python", "x.py", "tests/missing.py"], str(tmp_path)) == []
    )


def test_pytest_exit_4_and_5_are_nothing_ran():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "dev"))
    import gpuq_preflight as gp

    assert gp.nothing_ran(["python", "-m", "pytest", "a.py"], 4)
    assert gp.nothing_ran(["bash", "-c", "cd x && pytest a.py"], 5)
    assert not gp.nothing_ran(["python", "-m", "pytest", "a.py"], 1)
    assert not gp.nothing_ran(["python", "x.py"], 4)


def test_learned_timeout_ignores_a_job_of_another_program_with_the_same_label_words():
    """A 57 min `yunshu_verify session` raised every 9 min refequiv of the same model to 86 min (it sat in the long lane)."""
    now = 1_000_000.0
    session = [
        "env",
        "PYTHONPATH=/x",
        "/v/bin/python3",
        "-m",
        "yunshu_verify",
        "session",
        "--model",
        "m",
    ]
    refeq = [
        "env",
        "PYTHONPATH=/x",
        "/v/bin/python3",
        "-m",
        "yunshu_verify.refequiv.runner",
        "--base-tree",
        "t",
    ]
    hist = [
        dict(
            id="s",
            label="verify-m1-27b-oq4e-893-m1-27b-oq4e",
            state="done",
            started=now - 4000,
            ended=now - 100,
            cmd=session,
        )
    ]
    new = "verify2-refequiv-m1-27b-oq4e-697b1b1-0b2d770"
    assert (
        pf.program(session) == "yunshu_verify session"
        and pf.program(refeq) == "yunshu_verify.refequiv.runner"
    )
    assert (
        pf.program(["python", "scripts/research/probe.py", "a"]) == "probe.py"
        and pf.program([]) is None
    )
    assert pf.learned_timeout(new, 22 * 60, hist, now, cmd=refeq) == (22 * 60, None)
    # the same program is still learned from, and a caller without a command keeps the old behaviour
    assert (
        pf.learned_timeout(new, 22 * 60, [{**hist[0], "cmd": refeq}], now, cmd=refeq)[0]
        > 22 * 60
    )
    assert pf.learned_timeout(new, 22 * 60, hist, now)[0] > 22 * 60
