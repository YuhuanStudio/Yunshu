#!/usr/bin/env python3
"""Dry-run plan for moving tests/unit/test_*.py into one directory per tier (MS-153 / B7). Prints moves only; never runs git mv.

    python3 scripts/dev/tests_unit_move_plan.py            # counts per tier + one `git mv` line per file
    python3 scripts/dev/tests_unit_move_plan.py --counts   # counts only

The tier of each file is tests/support/tiers.py (tier_of), the same rule the conftest uses for markers. Not done here: rewriting
conftest / pyproject paths, so a real move needs that step too."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from tests.support import tiers  # noqa: E402


def plan(unit_dir: Path = REPO / "tests" / "unit") -> list[tuple[str, str]]:
    """(source, destination) pairs, both repo-relative: every top-level test_*.py goes to tests/unit/<tier>/."""
    moves = []
    for path in sorted(unit_dir.glob("test_*.py")):
        rel = path.relative_to(REPO).as_posix()
        moves.append((rel, f"tests/unit/{tiers.tier_of(rel)}/{path.name}"))
    return moves


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--counts", action="store_true", help="print only the per-tier counts"
    )
    args = ap.parse_args()
    moves = plan()
    counts = Counter(dst.split("/")[2] for _, dst in moves)
    for tier in tiers.TIERS:
        print(f"{tier}\t{counts.get(tier, 0)}")
    if not args.counts:
        for src, dst in moves:
            print(f"git mv {src} {dst}")
    print(f"dry run: {len(moves)} files, nothing moved")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
