#!/usr/bin/env python3
"""The one worktree sweep tool: removes clean, old, safely-kept worktrees. Dry run unless --apply.

    scripts/dev/worktree_sweep.py [--min-age-hours 48] [--apply] [--log FILE]

A worktree is removed only when ALL hold (``decide`` is the tested rule):
  * not the main checkout, not this checkout, not locked, directory present;
  * not named by any ``*_pin.json`` under <build>/competitors (competitor / fullcmp pins record the worktree and venv
    they were measured from), and not under verify/trees or snapshots (yv_tree_gc / snapshot owners manage those);
  * no process command line mentions its path;
  * ``git status`` is clean (untracked included; ignored build junk is not evidence) and the directory is older than the age;
  * its HEAD is on main or reachable from a local branch / tag (so removing the directory loses no commit).
Removal is plain ``git worktree remove`` (never --force); branches and tags are never touched.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)

NEVER_UNDER = ("verify/trees", "snapshots")


@dataclass
class Worktree:
    path: str
    head: str = ""
    branch: str = ""
    locked: bool = False
    exists: bool = True
    dirty: int = 0
    age_h: float = 0.0
    kept_by_ref: bool = False  # HEAD on main or reachable from a branch/tag
    live_process: bool = False


def pinned_paths(competitors: Path) -> set[str]:
    """Every absolute path string in any *_pin.json under competitors/ (worktree, venv, python_executable, ...)."""
    found: set[str] = set()

    def walk(x):
        if isinstance(x, str):
            if x.startswith("/"):
                found.add(x.rstrip("/"))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    for f in competitors.rglob("*_pin.json"):
        try:
            walk(json.loads(f.read_text()))
        except (OSError, ValueError):
            continue
    return found


def is_pinned(path: str, pins: set[str]) -> bool:
    p = path.rstrip("/")
    return any(q == p or q.startswith(p + "/") for q in pins)


def decide(
    w: Worktree,
    *,
    build: str,
    main_checkout: str,
    this_checkout: str,
    pins: set[str],
    min_age_h: float,
) -> str:
    """'' when the worktree may be removed, else the reason it stays."""
    p = w.path.rstrip("/")
    if p in (main_checkout.rstrip("/"), this_checkout.rstrip("/")):
        return "main or current checkout"
    if any(f"/{seg}/" in p + "/" for seg in NEVER_UNDER):
        return "under verify/trees or snapshots"
    if not p.startswith(build.rstrip("/") + "/"):
        return "outside the build root"
    if is_pinned(p, pins):
        return "named by a *_pin.json"
    if w.locked:
        return "locked"
    if not w.exists:
        return "directory missing (git worktree prune)"
    if w.live_process:
        return "a process mentions it"
    if w.dirty:
        return "dirty"
    if w.age_h <= min_age_h:
        return "recent"
    if not w.kept_by_ref:
        return "HEAD not kept by main, a branch or a tag"
    return ""


def _git(*a, cwd=None):
    return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True).stdout


def listing(repo: Path) -> list[Worktree]:
    """Cheap facts only (path, HEAD, branch, lock, exists, process); ``fill`` adds the expensive ones."""
    out = []
    ps = subprocess.run(
        ["ps", "-axo", "command"], capture_output=True, text=True
    ).stdout
    for blk in _git("worktree", "list", "--porcelain", cwd=repo).split("\n\n"):
        d: dict = {}
        for line in blk.split("\n"):
            k, _, v = line.partition(" ")
            if k:
                d[k] = v or True
        p = d.get("worktree")
        if p:
            w = Worktree(
                path=p,
                head=d.get("HEAD", ""),
                branch=str(d.get("branch", "")),
                locked="locked" in d,
            )
            w.exists = os.path.isdir(p)
            w.live_process = w.exists and p in ps
            out.append(w)
    return out


def fill(w: Worktree, repo: Path) -> None:
    w.dirty = len(
        [x for x in _git("status", "--porcelain", cwd=w.path).split("\n") if x]
    )
    w.age_h = (time.time() - os.path.getmtime(w.path)) / 3600
    refs = _git(
        "for-each-ref",
        "--contains",
        w.head,
        "refs/heads",
        "refs/tags",
        "--format=%(refname)",
        cwd=repo,
    )
    w.kept_by_ref = bool(refs.split())


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--min-age-hours", type=float, default=48.0)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    this = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True
    ).stdout.strip()
    pins = pinned_paths(host.COMPETITORS)
    rows, removed = [], 0
    for w in listing(Path(this)):
        kw = dict(
            build=str(host.BUILD_ROOT),
            main_checkout=host.MAIN_CHECKOUT,
            this_checkout=this,
            pins=pins,
            min_age_h=a.min_age_hours,
        )
        # cheap guards first: status / for-each-ref only run for worktrees nothing else protects
        w.age_h, w.kept_by_ref = 1e9, True
        why = decide(w, **kw)
        if not why:
            fill(w, Path(this))
            why = decide(w, **kw)
        res = f"keep: {why}" if why else "remove"
        if not why and a.apply:
            r = subprocess.run(
                ["git", "worktree", "remove", w.path], capture_output=True, text=True
            )
            res = "removed" if r.returncode == 0 else f"failed: {r.stderr.strip()[:80]}"
            removed += r.returncode == 0
        rows.append(f"{w.path}\t{w.branch or '(detached)'}\t{int(w.age_h)}\t{res}")
    text = "path\tbranch\tage_h\tresult\n" + "\n".join(rows) + "\n"
    if a.log:
        Path(a.log).write_text(text)
    print(
        "\n".join(
            r
            for r in rows
            if not r.endswith(
                tuple(
                    f"keep: {x}"
                    for x in (
                        "recent",
                        "dirty",
                        "under verify/trees or snapshots",
                        "outside the build root",
                    )
                )
            )
        )
        or "nothing to remove"
    )
    print(
        f"{'removed' if a.apply else 'would remove'}: {removed if a.apply else sum(r.endswith('remove') for r in rows)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
