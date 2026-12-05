"""An A/B whose base is not an ancestor of the candidate is refused AT SUBMIT (nonzero exit, stderr), and ab-status / ab-wait say REFUSED
for a run that never queued. Before: the refusal went to ab.log after detaching, the submit looked fine and owners waited hours."""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import abrun, cli, cli_ab, queue, session  # noqa: E402


def git(repo: Path, *args: str) -> str:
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


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """main = A - B, branch cand = A - C (so main's tip B is not an ancestor of C)."""
    r = tmp_path / "r"
    r.mkdir()
    git(r, "init", "-q", "-b", "main")
    for name in ("a", "b"):
        (r / name).write_text(name)
        git(r, "add", name)
        git(r, "commit", "-q", "-m", name)
    git(r, "checkout", "-q", "-b", "cand", "HEAD~1")
    (r / "c").write_text("c")
    git(r, "add", "c")
    git(r, "commit", "-q", "-m", "c")
    monkeypatch.setattr(abrun, "REPO_ROOT", r)
    monkeypatch.setattr(cli_ab, "REPO_ROOT", r)
    monkeypatch.setattr(
        abrun,
        "resolve_arm",
        lambda name, spec, trees=None, pin=False: abrun.Arm(
            name, spec, git(r, "rev-parse", spec), r, ""
        ),
    )
    monkeypatch.setattr(session, "catalog_entry", lambda m: {"id": m})
    # the detached child is pinned to a frozen tree; this repo stands in for it
    monkeypatch.setattr(queue, "snapshot_tree", lambda *a, **k: r)
    popen = []
    real = subprocess.Popen
    mine = threading.get_ident()

    def guarded(*a, **k):
        if (
            threading.get_ident() != mine or (a and a[0] and a[0][0] == "git")
            # git is how the check works, and another thread's process (a leaked memory sampler's `ps`) is not this submit's; any other process of this thread is the detached run
        ):
            return real(*a, **k)
        popen.append(a)
        raise AssertionError("a process was started")

    monkeypatch.setattr(subprocess, "Popen", guarded)
    return r, popen


def submit(tmp_path, base, extra=()):
    return cli.main(
        [
            "ab",
            "--base",
            base,
            "--cand",
            "cand",
            "--model",
            "tiny-qwen35",
            "--suite",
            "smoke",
            "--label",
            "refusal",
            "--detach",
            "--results",
            str(tmp_path / "res"),
            *extra,
        ]
    )


def test_a_base_that_is_not_an_ancestor_is_refused_at_submit_with_nothing_started(
    repo, tmp_path, capsys
):
    _, popen = repo
    rc = submit(tmp_path, "main")
    err = capsys.readouterr().err
    assert rc == 2 and "is not an ancestor of cand" in err
    assert (
        popen == [] and not (tmp_path / "res").exists()
    )  # no process and no run directory: nothing that looks like a queued run


def test_not_ancestor_ok_lets_the_submission_through_to_the_detach(repo, tmp_path):
    with pytest.raises(
        AssertionError, match="a process was started"
    ):  # past the ancestry check, at the Popen of the detached run
        submit(tmp_path, "main", ["--base-not-ancestor-ok"])


def test_merge_base_is_explicit_and_prints_the_sha_it_picked(repo, tmp_path, capsys):
    r, _ = repo
    with pytest.raises(AssertionError, match="a process was started"):
        submit(tmp_path, "merge-base")
    out = capsys.readouterr().out
    assert f"picked {git(r, 'rev-parse', 'main~1')[:12]}" in out  # A, the branch point


def test_status_and_wait_say_refused_for_a_run_that_never_queued(tmp_path, capsys):
    d = tmp_path / "ab" / "dead"
    d.mkdir(parents=True)
    (d / "ab.log").write_text(
        "noise\nyunshu-verify ab: base abc is not an ancestor of cand def: the base has commit(s) the candidate lacks\n"
    )
    a = type("A", (), {"run": str(d)})()
    assert cli.cmd_ab_status(a) == 2
    assert (
        "REFUSED: yunshu-verify ab: base abc is not an ancestor"
        in capsys.readouterr().out
    )
    assert (
        cli.cmd_ab_wait(a) == 2
    )  # returns at once instead of waiting two minutes for a process that never existed
    (d / "state.json").write_text('{"label": "x", "jobs": {}}')
    assert cli.never_queued(d) is None  # a queued run is not reported as refused
    empty = tmp_path / "ab" / "none"
    empty.mkdir()
    assert "never queued" in cli.never_queued(empty)


def test_a_process_started_by_another_thread_is_not_counted_as_the_submit_s(
    repo, tmp_path
):
    """The guard is process-wide: a background `ps` sampler of a neighbouring test made this file flake twice under -n 8."""
    _, popen = repo
    out = []
    t = threading.Thread(
        target=lambda: out.append(subprocess.run(["true"], check=True).returncode)
    )
    t.start()
    t.join()
    assert out == [0] and popen == []
