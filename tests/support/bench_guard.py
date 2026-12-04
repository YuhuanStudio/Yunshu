"""Skip guards for tests that need the benchmark machine's pinned fullcmp run (census, pin files, the pinned
worktrees and venv pythons they name).

A path that cannot be stat'ed (an unmounted or stale SMB volume raises EINVAL) counts as absent: os.path.exists
and os.path.isfile return False for it, Path.exists() and Path.is_file() re-raise it and turn the guard into a
collection error. A guard names the first missing path so a skip says what is absent.
"""

from __future__ import annotations

import json
import os

from yunshu_verify import paths as _vpaths

BENCH_DIR = f"{_vpaths.BUILD_ROOT}/competitors/compsync/fullcmp-1103"
CENSUS = os.path.join(BENCH_DIR, "census.json")
DEV0_PIN = os.path.join(BENCH_DIR, "yunshu_pin.json")
PB2_PIN = os.path.join(BENCH_DIR, "yunshu_pb2_pin.json")
NEXT_PIN = os.path.join(BENCH_DIR, "yunshu_next_pin.json")


def missing_for_pin(pin_file: str) -> str | None:
    """The first absent path a pin needs (the pin file, its worktree, its python), else None."""
    if not os.path.isfile(pin_file):
        return pin_file
    try:
        with open(pin_file, encoding="utf-8") as fh:
            pin = json.load(fh)
    except (OSError, ValueError):
        return pin_file
    for key in ("worktree", "python_executable"):
        path = pin.get(key)
        if isinstance(path, str) and not os.path.exists(path):
            return path
    return None


def bench_missing(pins: tuple[str, ...] = (DEV0_PIN, PB2_PIN)) -> str | None:
    """The first absent path of the bench run (census, then each pin's tree and venv), else None."""
    if not os.path.isfile(CENSUS):
        return CENSUS
    for pin in pins:
        missing = missing_for_pin(pin)
        if missing:
            return missing
    return None
