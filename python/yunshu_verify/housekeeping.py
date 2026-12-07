"""Nightly housekeeping: remove old detached verify worktrees and delete branches already merged into main.

The nightly job runs this before its models (cmd_nightly) so trees and branches never pile up again (R-6).
Both steps only remove what is provably unused: scripts/dev/yv_tree_gc.py has its own safety rules; the branch sweep
uses `git branch -d` (refuses unmerged), and skips main, a branch checked out in any worktree, a branch whose tip is
main's tip (a fresh line that has no commit yet) and one whose tip commit is younger than MIN_AGE_H.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from . import paths

REPO = Path(__file__).resolve().parents[2]
CENSUS_ROOT = str(paths.SNAPSHOTS)
MIN_AGE_H = 48


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout


def merged_branches(
    repo: Path, now: float | None = None, min_age_h: float = MIN_AGE_H
) -> list[str]:
    """Local branches merged into main that are safe to delete."""
    now = time.time() if now is None else now
    try:
        main_tip = _git(repo, "rev-parse", "--verify", "--quiet", "main").strip()
    except subprocess.CalledProcessError:
        return []  # a checkout with no local main (a CI tag checkout, a bare fetch): nothing is "merged into main"
    in_use = set()
    for line in _git(repo, "worktree", "list", "--porcelain").splitlines():
        if line.startswith("branch refs/heads/"):
            in_use.add(line[len("branch refs/heads/") :])
    out = []
    for name in _git(
        repo, "for-each-ref", "--merged=main", "--format=%(refname:short)", "refs/heads"
    ).split():
        if name == "main" or name in in_use:
            continue
        tip = _git(repo, "rev-parse", name).strip()
        if tip == main_tip:
            continue
        if (
            now - int(_git(repo, "log", "-1", "--format=%ct", name).strip())
            < min_age_h * 3600
        ):
            continue
        out.append(name)
    return out


def sweep_branches(repo: Path, apply: bool) -> list[str]:
    done = []
    for name in merged_branches(repo):
        if apply:
            r = subprocess.run(
                ["git", "-C", str(repo), "branch", "-d", name],
                capture_output=True,
                text=True,
            )
            if r.returncode:
                print(f"housekeeping: kept {name}: {r.stderr.strip()}")
                continue
        done.append(name)
    print(
        f"housekeeping: {len(done)} merged branch(es) {'deleted' if apply else 'would be deleted'}: {' '.join(done)}"
    )
    return done


def run(apply: bool, repo: Path = REPO, main_checkout: Path | None = None) -> int:
    """Tree GC then branch sweep; returns 0 unless the tree GC itself failed (a failure is printed, not fatal for the models)."""
    cmd = [
        sys.executable,
        str(repo / "scripts/dev/yv_tree_gc.py"),
        "--census-root",
        CENSUS_ROOT,
    ]
    if apply:
        cmd.append("--apply")
    rc = subprocess.run(cmd).returncode
    if rc:
        print(f"housekeeping: yv_tree_gc exited {rc}")
    sweep_branches(repo, apply)
    # MS-151: one PERF_TREND.md entry per merged decided A/B verdict, never by hand
    if apply:
        from . import perf_trend_log

        try:
            # the main checkout, never a snapshot tree
            written = perf_trend_log.sync(Path(main_checkout or paths.MAIN_CHECKOUT))
        except (OSError, ValueError) as exc:
            print(f"housekeeping: PERF_TREND sync failed: {exc}")
        else:
            print(
                f"housekeeping: {len(written)} merged verdict(s) appended to PERF_TREND.md"
            )
    return rc
