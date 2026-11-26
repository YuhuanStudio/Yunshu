#!/usr/bin/env python3
"""Print which tier (cpu / mlx / e2e / gpu) every unit-test file is in, or one tier's files (MS-153).

    python3 scripts/dev/test_tiers.py              # counts per tier
    python3 scripts/dev/test_tiers.py --list cpu   # the files of one tier
    python3 scripts/dev/test_tiers.py --file tests/unit/test_x.py

The rule is tests/support/tiers.py (the conftest adds the same marker to every test, so ``pytest -m cpu`` selects the same files)."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from tests.support import tiers  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list", choices=tiers.TIERS)
    ap.add_argument("--file")
    a = ap.parse_args()
    if a.file:
        print(tiers.tier_of(str(Path(a.file).resolve())))
        return 0
    files = sorted((REPO / "tests/unit").glob("test_*.py"))
    by = {f: tiers.tier_of(str(f)) for f in files}
    if a.list:
        print("\n".join(str(f.relative_to(REPO)) for f, t in by.items() if t == a.list))
        return 0
    c = Counter(by.values())
    print(f"{len(files)} test files: " + ", ".join(f"{t} {c[t]}" for t in tiers.TIERS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
