"""Concurrent submits of one commit each take the snapshot tree: none may fail (3 `yunshu-verify gpu` runs in a row crashed with a
CalledProcessError because the loser looked at a half-checked-out tree and called it a different commit)."""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import queue  # noqa: E402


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


def test_eight_concurrent_snapshots_of_one_commit_all_succeed(tmp_path, monkeypatch):
    repo = tmp_path / "r"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    for i in range(
        400
        # many files: the checkout takes long enough for the others to see a half-built directory
    ):
        (repo / f"f{i}").write_text(str(i))
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "x")
    monkeypatch.setattr(queue, "REPO_ROOT", repo)
    monkeypatch.setattr(queue, "SNAPSHOTS", tmp_path / "snaps")
    results: list = []

    def one():
        try:
            results.append(queue.snapshot_tree(lambda s: None))
        except Exception as e:  # noqa: BLE001
            results.append(e)

    ts = [threading.Thread(target=one) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=120)
    errs = [r for r in results if isinstance(r, Exception)]
    assert not errs and len(results) == 8, errs[:2]
    d = results[0]
    assert (
        all(r == d for r in results) and (d / "f399").exists()
    )  # one tree, fully checked out


def test_worktree_add_for_one_snapshot_never_runs_twice_at_once(tmp_path, monkeypatch):
    """Deterministic form of the race: two ``git worktree add`` of one directory overlapping in time is what made the loser fail."""
    import time

    repo = tmp_path / "r"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    (repo / "a").write_text("a")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "x")
    monkeypatch.setattr(queue, "REPO_ROOT", repo)
    monkeypatch.setattr(queue, "SNAPSHOTS", tmp_path / "snaps")
    real, state = subprocess.run, {"now": 0, "max": 0}
    guard = threading.Lock()

    def slow_run(cmd, *a, **k):
        if isinstance(cmd, list) and "worktree" in cmd and "add" in cmd:
            with guard:
                state["now"] += 1
                state["max"] = max(state["max"], state["now"])
            time.sleep(0.4)  # a long checkout
            try:
                return real(cmd, *a, **k)
            finally:
                with guard:
                    state["now"] -= 1
        return real(cmd, *a, **k)

    monkeypatch.setattr(queue.subprocess, "run", slow_run)
    results: list = []
    # all six reach snapshot_tree together, so an unserialised add would overlap inside the 0.4 s checkout
    start = threading.Barrier(6)

    def one():
        start.wait(30)
        results.append(queue.snapshot_tree(lambda s: None))

    ts = [threading.Thread(target=one) for _ in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=60)
    assert state["max"] == 1, f"{state['max']} worktree adds overlapped"
    assert len(results) == 6
