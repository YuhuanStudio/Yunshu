"""Two concurrent builds of one sha both succeed (refequiv submits raced on `git worktree add`)."""

import subprocess
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import abrun  # noqa: E402


def test_two_concurrent_builds_of_one_sha_both_succeed(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()

    def run(*a):
        return subprocess.run(
            ["git", *a], cwd=repo, check=True, capture_output=True, text=True
        ).stdout.strip()

    run("init", "-q")
    (repo / "f").write_text("x")
    run("add", "f")
    run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c")
    sha = run("rev-parse", "HEAD")
    path = tmp_path / "trees" / sha[:12]
    errs, bar = [], threading.Barrier(2)

    def go():
        try:
            bar.wait()
            abrun.ensure_tree(path, sha, cwd=repo)
        except Exception as exc:  # noqa: BLE001
            errs.append(exc)

    ts = [threading.Thread(target=go) for _ in range(2)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs and (path / "f").read_text() == "x"


def test_refequiv_labels_of_two_pairs_differ():
    from yunshu_verify import cli

    a = cli.refequiv_label("m", "aaaaaaa1", "bbbbbbb1")
    assert a != cli.refequiv_label("m", "aaaaaaa1", "ccccccc1") and a.startswith(
        "verify2-refequiv-m-"
    )
