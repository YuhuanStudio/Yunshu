"""Byte-code cache that survives m3run's per-job worktrees.

Every m3run job is a fresh detached worktree, so no ``__pycache__`` exists and pytest re-runs its assertion rewrite
(parse + rewrite + compile) on every test file of every xdist worker, ~20 s of a 26 s collection. A pyc is valid for a source
with the same (mtime, size) header, so ``prep`` pins every tracked .py file's mtime to a function of its content and
restores the seed's ``__pycache__`` trees, and ``save`` copies the new ones back to the seed. The key is content, not path:
the seed is relative to the checkout root (the worktree path differs per job).

  m3run_pyc.py prep SEED   (cwd = worktree)
  m3run_pyc.py save SEED   (cwd = worktree)
"""

from __future__ import annotations

import os
import subprocess
import sys
import zlib
from pathlib import Path

ROOTS = ("tests/", "python/", "scripts/")
BASE = 1_000_000_000  # a pyc header holds a 32-bit mtime; content-derived values stay well inside it


def pin_mtimes(top: Path) -> int:
    out = subprocess.run(
        ["git", "ls-files", "-z", "--", "*.py"],
        cwd=top,
        capture_output=True,
        check=True,
    ).stdout
    n = 0
    for rel in out.decode().split("\0"):
        if not rel.endswith(".py") or not rel.startswith(ROOTS):
            continue
        p = top / rel
        try:
            data = p.read_bytes()
        except OSError:
            continue
        t = BASE + zlib.crc32(data) % 2_000_000_000
        os.utime(p, (t, t))
        n += 1
    return n


def rsync(src: Path, dst: Path, only_pycache: bool) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    cmd = ["rsync", "-a", "--prune-empty-dirs"]
    if only_pycache:
        cmd += ["--include=*/", "--include=__pycache__/***", "--exclude=*"]
    subprocess.run([*cmd, f"{src}/", f"{dst}/"], check=False, stderr=subprocess.DEVNULL)


def prune_orphans(seed: Path, top: Path) -> int:
    """Drop byte-code trees whose package is gone from this checkout, in the worktree and in the seed. The seed outlives every
    checkout, so without this a deleted package (python/yunshu_gateway/engine, 11-16) came back as a ``__pycache__``-only directory
    in every fresh worktree and failed test_no_gateway_engine_module_and_no_module_level_engine_global on every M3 run."""
    import shutil

    n = 0
    for r in ROOTS:
        for cache in (
            sorted((top / r).rglob("__pycache__")) if (top / r).is_dir() else []
        ):
            parent = cache.parent
            if any(parent.glob("*.py")):
                continue
            rel = parent.relative_to(top)
            for d in (top / rel, seed / rel):
                shutil.rmtree(d / "__pycache__", ignore_errors=True)
                if d.is_dir() and not any(d.iterdir()):
                    d.rmdir()
            n += 1
    return n


def main(argv: list[str]) -> int:
    if len(argv) != 3 or argv[1] not in ("prep", "save"):
        print(__doc__, file=sys.stderr)
        return 2
    seed, top = Path(argv[2]), Path.cwd()
    if argv[1] == "prep":
        n = pin_mtimes(top)
        rsync(seed, top, only_pycache=False)
        gone = prune_orphans(seed, top)
        print(
            f"m3run_pyc: pinned {n} mtimes, seed restored, {gone} orphan byte-code trees pruned",
            file=sys.stderr,
        )
    else:
        # only the three roots: the venv and .git are never copied
        for r in ROOTS:
            if (top / r).is_dir():
                rsync(top / r, seed / r, only_pycache=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
