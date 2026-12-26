"""Run-owned detached checkouts for comparison pins."""

from __future__ import annotations

import contextlib
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path


class UnknownCommitError(ValueError):
    """A requested comparison commit is not present locally."""


def resolve_commit(repo: Path, revision: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify", f"{revision}^{{commit}}"],
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise UnknownCommitError(f"Unknown commit: {revision}")
    return result.stdout.strip()


class Checkouts:
    def __init__(self, repo: Path, output: Path):
        self.repo = Path(repo)
        self.output = Path(output)
        self.root = None
        self.trees = {}
        self.previous = None

    def __enter__(self):
        self.output.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix="checkouts-", dir=self.output))
        self.previous = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, self._terminate)
        return self

    def _terminate(self, signum, frame):
        raise SystemExit(128 + signum)

    def checkout(self, revision: str) -> Path:
        sha = resolve_commit(self.repo, revision)
        tree = self.root / sha
        if tree.exists():
            head = subprocess.run(
                ["git", "-C", str(tree), "rev-parse", "HEAD"],
                text=True,
                capture_output=True,
            )
            clean = subprocess.run(
                ["git", "-C", str(tree), "status", "--porcelain"],
                text=True,
                capture_output=True,
            )
            if (
                head.returncode == 0
                and head.stdout.strip() == sha
                and clean.returncode == 0
                and not clean.stdout
            ):
                self.trees[sha] = tree
                return tree
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(self.repo),
                    "worktree",
                    "remove",
                    "--force",
                    str(tree),
                ],
                check=True,
                capture_output=True,
            )
        elif sha in self.trees:
            # A caller removed the directory. Remove its stale registration first.
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(self.repo),
                    "worktree",
                    "remove",
                    "--force",
                    str(tree),
                ],
                # It may already have been unregistered as well as removed.
                check=False,
                capture_output=True,
            )
        self.trees[sha] = tree
        subprocess.run(
            [
                "git",
                "-C",
                str(self.repo),
                "worktree",
                "add",
                "--detach",
                str(tree),
                sha,
            ],
            check=True,
            capture_output=True,
        )
        return tree

    def __exit__(self, exc_type, exc, tb):
        signal.signal(signal.SIGTERM, self.previous)
        for tree in self.trees.values():
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(self.repo),
                    "worktree",
                    "remove",
                    "--force",
                    str(tree),
                ],
                capture_output=True,
            )
        with contextlib.suppress(FileNotFoundError):
            shutil.rmtree(self.root)
