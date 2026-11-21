"""Honest GPU-time estimate of an A/B correctness job from the events of earlier runs (pure Python, no MLX).

The queue's short lane (a job declaring a timeout of at most 10 min may run between the cells of a long suite) only helps a job that
declares an honest timeout. The fixed estimate (300 s of load per arm plus the declared cell estimates, times 1.5) put a 104 s identity job
at 31 min, so it waited 61 min behind long speed jobs. This reads what the same (model, cell) really took.
"""

from __future__ import annotations

import json
from pathlib import Path

MIN_SAMPLES = 3
SAFETY = 1.5  # over the p90 of the measured seconds
FLOOR_MIN = 3.0
OVERHEAD_S = 60.0  # job start, tree sync, result write


def p90(xs: list[float]) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(0.9 * len(s)))]


def history(results: Path, model: str, limit: int = 400) -> dict:
    """``{"cells": {cell_id: [wall_s]}, "loads": [load_s]}`` of the stored runs of ``model`` (newest ``limit`` event files)."""
    cells: dict[str, list[float]] = {}
    loads: list[float] = []
    files = sorted(
        (results / "ab").glob("*/*.events.jsonl"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:limit]
    for f in files:
        try:
            lines = f.read_text().splitlines()
        except OSError:
            continue
        for ln in lines:
            try:
                e = json.loads(ln)
            except ValueError:
                continue
            if e.get("model") != model:
                continue
            if (
                e.get("t") == "session"
                and e.get("status") == "done"
                and isinstance(e.get("load_s"), (int, float))
            ):
                loads.append(float(e["load_s"]))
            elif (
                e.get("t") == "cell"
                and e.get("status") in ("PASS", "FAIL")
                and isinstance(e.get("wall_s"), (int, float))
            ):
                cells.setdefault(str(e.get("cell_id")), []).append(float(e["wall_s"]))
    return {"cells": cells, "loads": loads}


def estimate_s(arm_cells: list[list[str]], hist: dict) -> float | None:
    """p90 seconds of the whole job (one load per arm plus its cells, measured), or None when any cell or the load lacks ``MIN_SAMPLES``."""
    loads = hist.get("loads") or []
    if len(loads) < MIN_SAMPLES:
        return None
    load = p90(loads)
    total = OVERHEAD_S
    for cells in arm_cells:
        total += load
        for c in cells:
            xs = hist.get("cells", {}).get(c) or []
            if len(xs) < MIN_SAMPLES:
                return None
            total += p90(xs)
    return total


def timeout_min(
    arm_cells: list[list[str]], hist: dict, fallback_min: float
) -> tuple[float, str]:
    """(minutes to declare, why). The measured p90 x 1.5 (floor 3 min) when there is history, else the caller's fallback."""
    est = estimate_s(arm_cells, hist)
    if est is None:
        return fallback_min, "no history for every cell: fixed estimate"
    t = max(FLOOR_MIN, est * SAFETY / 60)
    return min(t, fallback_min), f"measured p90 {est:.0f} s x {SAFETY}"
