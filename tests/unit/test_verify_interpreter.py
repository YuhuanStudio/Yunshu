"""11-24: a queued job died after 3 s with `No module named 'mlx_vlm'` because the submitting interpreter was a git worktree's own .venv. yunshu-verify now
refuses at submit time when the interpreter it will launch cannot import the engine dependencies."""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest

from yunshu_verify import cli, interpreter


@pytest.fixture(autouse=True)
def _check_on(monkeypatch):
    monkeypatch.setattr(interpreter, "check_enabled", True)


def bare_python() -> str:
    """An interpreter that certainly has no mlx_vlm: the system python (a worktree-.venv stand-in)."""
    for cand in ("/usr/bin/python3", shutil.which("python3-bare") or ""):
        if (
            cand
            and subprocess.run(
                [cand, "-c", "import mlx_vlm"], capture_output=True
            ).returncode
            != 0
        ):
            return cand
    pytest.skip("no interpreter without mlx_vlm on this machine")


def test_an_interpreter_without_the_engine_dependencies_is_refused_with_its_path_and_the_fix():
    bad = bare_python()
    msg = interpreter.problem(bad)
    assert (
        msg
        and bad in msg
        and "mlx_vlm" in msg
        and "refusing to submit" in msg
        and "worktree" in msg
    )
    assert (
        interpreter.require("ab", bad) == 2
        and interpreter.require("refequiv", bad) == 2
    )


def test_an_interpreter_that_imports_both_packages_is_accepted():
    ok = subprocess.CompletedProcess([], 0, "", "")
    assert interpreter.problem("/x/python", run=lambda *a, **k: ok) is None
    assert interpreter.require("ab", "/x/python", run=lambda *a, **k: ok) == 0


def test_only_the_commands_that_submit_jobs_are_checked():
    bad = bare_python()
    assert (
        interpreter.require("coverage", bad) == 0
        and interpreter.require("runs", bad) == 0
    )
    assert {"ab", "refequiv", "session", "run", "nightly"} <= set(
        interpreter.submitting
    )


def test_the_cli_refuses_before_a_refequiv_or_ab_submits_anything(monkeypatch, capsys):
    monkeypatch.setattr(
        interpreter, "problem", lambda *a, **k: "refusing to submit: bad interpreter"
    )
    called = []
    monkeypatch.setattr(cli, "cmd_refequiv", lambda a: called.append(a) or 0)
    rc = cli.main(["refequiv", "--base", "a", "--cand", "b", "--model", "m"])
    assert rc == 2 and not called and "refusing to submit" in capsys.readouterr().err
    assert cli.main(["coverage"]) in (0, 1)  # a read-only command is not blocked


def test_the_fix_names_the_main_checkout_interpreter_when_it_has_one(
    tmp_path, monkeypatch
):
    main = tmp_path / "main"
    (main / ".venv/bin").mkdir(parents=True)
    (main / ".venv/bin/python").write_text("")
    subprocess.run(["git", "init", "-q", str(main)], check=True)
    wt = tmp_path / "wt"
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "a",
        "GIT_AUTHOR_EMAIL": "a@b",
        "GIT_COMMITTER_NAME": "a",
        "GIT_COMMITTER_EMAIL": "a@b",
    }
    subprocess.run(
        ["git", "-C", str(main), "commit", "-q", "--allow-empty", "-m", "x"],
        check=True,
        env=env,
    )
    subprocess.run(
        ["git", "-C", str(main), "worktree", "add", "-q", str(wt)], check=True
    )
    assert interpreter.main_checkout_python(wt) == str(main / ".venv/bin/python")


def test_the_probe_does_not_import_the_model_packages():
    """The old probe imported mlx_vlm + mlx_lm: seconds of CPU that gpuq saw as a busy foreign model process during timing jobs."""
    assert (
        "find_spec" in interpreter.probe and "import mlx_vlm" not in interpreter.probe
    )
    import subprocess
    import sys

    assert subprocess.run([sys.executable, "-c", interpreter.probe]).returncode in (
        0,
        1,
    )
