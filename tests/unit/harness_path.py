"""Where the research harness lives, for tests: one place to change when harness files are archived or promoted.

``harness_path("x.py")`` is a file or directory under it; ``use_harness("sub")`` puts that directory on ``sys.path``
(at the front, as every test did before) so ``import tfbench`` style imports work."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HARNESS = ROOT / "scripts" / "research"


def harness_path(*parts: str) -> Path:
    return HARNESS.joinpath(*parts)


def use_harness(*sub: str) -> Path:
    p = harness_path(*sub)
    if not sys.path or sys.path[0] != str(p):
        sys.path.insert(0, str(p))
    return p
