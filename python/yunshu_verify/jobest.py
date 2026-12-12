"""Honest GPU-time estimate of an A/B correctness job from the events of earlier runs (pure Python, no MLX).

The queue's short lane (a job declaring a timeout of at most 10 min may run between the cells of a long suite) only helps a job that
declares an honest timeout. The fixed estimate (300 s of load per arm plus the declared cell estimates, times 1.5) put a 104 s identity job
at 31 min, so it waited 61 min behind long speed jobs. This reads what the same (model, cell) really took.
"""

from __future__ import annotations

import json
import math
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

MIN_SAMPLES = 3
SAFETY = 1.5  # over the p90 of the measured seconds
FLOOR_MIN = 3.0
OVERHEAD_S = 60.0  # job start, tree sync, result write


_CACHE_MAX = 8192
_cache: OrderedDict[tuple[Path, str], tuple[tuple[int, int, int, int], Any]] = (
    OrderedDict()
)


# a file this fresh is not cached: an in-place rewrite inside the timestamp granularity would be missed
_RACY_NS = 2_000_000_000


def _stat_key(path: Path) -> tuple[int, int, int, int]:
    st = path.stat()
    return st.st_mtime_ns, st.st_size, st.st_ino, st.st_ctime_ns


def _cached(path: Path, parse, tag: str = ""):
    """``parse(path)`` of a stored run file, kept while the file is unchanged (mtime and size): a verify run submits many jobs, each of
    which used to re-read and re-parse the same hundreds of files. Raises OSError / ValueError like the read itself."""
    key = _stat_key(path)
    ck = (path, tag)
    hit = _cache.get(ck)
    if hit is not None and hit[0] == key:
        _cache.move_to_end(ck)
        return hit[1]
    value = parse(path)
    if time.time_ns() - key[0] <= _RACY_NS:
        _cache.pop(ck, None)
        return value
    _cache[ck] = (key, value)
    while len(_cache) > _CACHE_MAX:
        _cache.popitem(last=False)
    return value


def _read_json(path: Path):
    return json.loads(path.read_text())


def p90(xs: list[float]) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(0.9 * len(s)))]


def _events_of(path: Path, model: str) -> tuple[list[float], list[tuple[str, float]]]:
    """``(load seconds, (cell id, wall seconds))`` of one events file for ``model``."""
    loads: list[float] = []
    cells: list[tuple[str, float]] = []
    for ln in path.read_text().splitlines():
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
            cells.append((str(e.get("cell_id")), float(e["wall_s"])))
    return loads, cells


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
            f_loads, f_cells = _cached(f, lambda p, m=model: _events_of(p, m), model)
        except OSError:
            continue
        loads += f_loads
        for cell, wall in f_cells:
            cells.setdefault(cell, []).append(wall)
    return {"cells": cells, "loads": loads}


def estimate_s(
    arm_cells: list[list[str]], hist: dict, declared: dict[str, float] | None = None
) -> float | None:
    """p90 seconds of the whole job (one load per arm plus its cells, measured). A cell without ``MIN_SAMPLES`` uses its declared estimate
    (``declared``), so one new cell does not send the whole job back to the fixed 60 min; None when the load or an undeclared cell lacks samples."""
    loads = hist.get("loads") or []
    if len(loads) < MIN_SAMPLES:
        return None
    load = p90(loads)
    total = OVERHEAD_S
    for cells in arm_cells:
        total += load
        for c in cells:
            xs = hist.get("cells", {}).get(c) or []
            if len(xs) >= MIN_SAMPLES:
                total += p90(xs)
            elif declared and c in declared:
                total += declared[c]
            else:
                return None
    return total


def timeout_min(
    arm_cells: list[list[str]],
    hist: dict,
    fallback_min: float,
    declared: dict[str, float] | None = None,
) -> tuple[float, str]:
    """(minutes to declare, why). The measured p90 x 1.5 (floor 3 min) when there is history, else the caller's fallback."""
    est = estimate_s(arm_cells, hist, declared)
    if est is None:
        return fallback_min, "no history for every cell: fixed estimate"
    t = max(FLOOR_MIN, est * SAFETY / 60)
    return min(t, fallback_min), f"measured p90 {est:.0f} s x {SAFETY}"


# over the p95 of the whole-job wall time of the same (model, cell set, arm count)
WHOLE_SAFETY = 1.3


def p95(xs: list[float]) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, math.ceil(0.95 * len(s)) - 1)]


def signature(arm_cells: list[list[str]], shape: dict | None = None) -> str:
    """The job's shape: arm count and each arm's cell list (a base/cand/candoff identity job differs from a two-arm one). ``shape`` (timing
    jobs: ctx overrides, long pairs, rounds) makes a run with other lengths another shape; without it the key is the plain cell list."""
    base = [list(c) for c in arm_cells]
    return json.dumps([base, shape]) if shape else json.dumps(base)


def _finished_jobs(
    results: Path,
    model: str,
    limit: int,
    timing: bool,
    clean: bool = True,
    shaped: bool = False,
):
    """``(signature, state record)`` of the finished, complete jobs of ``model`` in the stored runs' state.json (newest first); with
    ``timing`` the timing jobs, whose contended / paused runs are left out (they were rerun and their time is not what the job costs)."""
    states = sorted(
        (results / "ab").glob("*/state.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:limit]
    for f in states:
        try:
            jobs = _cached(f, _read_json).get("jobs") or {}
        except (OSError, ValueError):
            continue
        for key, rec in jobs.items():
            if (
                not isinstance(rec, dict)
                or not rec.get("final")
                or not rec.get("complete")
                or bool(rec.get("timing")) != timing
                or (timing and clean and (rec.get("contended") or rec.get("paused")))
                or not isinstance(rec.get("gpu_s"), (int, float))
                or rec["gpu_s"] <= 0
            ):
                continue
            try:
                spec = _cached(f.parent / f"{key}.spec.json", _read_json)
            except (OSError, ValueError):
                continue
            if spec.get("model") != model:
                continue
            yield (
                signature(
                    [a.get("cells") or [] for a in spec.get("arms", [])],
                    (spec.get("shape") or None) if shaped else None,
                ),
                rec,
            )


def job_history(
    results: Path,
    model: str,
    limit: int = 600,
    timing: bool = False,
    shaped: bool = False,
) -> dict[str, list[float]]:
    """``{signature: [gpu_s]}`` of the finished, complete, non-timing jobs (``timing=True``: the timing jobs) of ``model`` in the stored
    runs' state.json (a job that overran its short timeout was resubmitted, and its final record is the resubmit's real time: the
    estimator learns from the overrun)."""
    out: dict[str, list[float]] = {}
    for sig, rec in _finished_jobs(results, model, limit, timing, shaped=shaped):
        out.setdefault(sig, []).append(float(rec["gpu_s"]))
    return out


PEAK_MARGIN = 1.05  # over the highest measured peak of the same job shape
PEAK_CAP_GB = 100.0  # the gpuq budget is about 101 GiB


def peak_history(
    results: Path, jobs_dir: Path, model: str, limit: int = 600, timing: bool = False
) -> dict[str, list[float]]:
    """``{signature: [peak_gb]}`` of the same finished jobs, the peak read from the gpuq record of each (``peak_gb``): what a job of
    this shape really held, swap-affected runs included (a peak above the declaration is the evidence the declaration was low)."""
    out: dict[str, list[float]] = {}
    for sig, rec in _finished_jobs(results, model, limit, timing, clean=False):
        try:
            peak = float(
                _cached(
                    next(
                        p
                        for p in (
                            jobs_dir / f"{rec.get('job')}.json",
                            jobs_dir / "archive" / f"{rec.get('job')}.json",
                        )
                        if p.exists() or p.parent.name == "archive"
                    ),
                    _read_json,
                ).get("peak_gb")
                or 0.0
            )
        except (OSError, ValueError, TypeError):
            continue
        if peak > 0:
            out.setdefault(sig, []).append(peak)
    return out


def _memory_cell_peaks(
    arm_cells: list[list[str]], peaks: dict[str, list[float]]
) -> list[float]:
    """Peaks of finished jobs (any shape) that shared a ``memory`` cell with this one: a memory ladder sets the job's peak whatever else runs beside it
    (fv2-aa-27b-1201: no job of the identity,memory,conc shape on record, declared the 70 GB catalog reservation and held 82 GB; the memory cell of earlier 27B jobs peaked 75 GB)."""
    mine = {c for a in arm_cells for c in a if "memory" in c}
    if not mine:
        return []
    out: list[float] = []
    for sig, xs in peaks.items():
        try:
            parsed = json.loads(sig)
        except ValueError:
            continue
        base = parsed[0] if len(parsed) == 2 and isinstance(parsed[1], dict) else parsed
        if any(c in mine for a in base if isinstance(a, list) for c in a):
            out += xs
    return out


def measured_mem_gb(
    arm_cells: list[list[str]], peaks: dict[str, list[float]], declared_gb: float
) -> tuple[float, str]:
    """(GB to declare, why): the larger of ``declared_gb`` and the highest measured peak of the same job shape x 1.05 (rounded up,
    capped at the queue budget); ``declared_gb`` unchanged with no history. With at least ``MIN_SAMPLES`` peaks the measured peak x 1.05
    decides even below ``declared_gb``: a catalog reservation is a guess for a shape that never ran."""
    xs = peaks.get(signature(arm_cells)) or []
    if not xs:
        # a job of another shape that ran the same memory ladder held what this one will
        xs = _memory_cell_peaks(arm_cells, peaks)
    if not xs:
        return declared_gb, "no peak history: catalog reservation"
    raw = math.ceil(max(xs) * PEAK_MARGIN)
    want = min(PEAK_CAP_GB, raw)
    # the margin does not fit the queue budget: say so, whatever is declared
    if raw > PEAK_CAP_GB:
        return (
            max(declared_gb, float(want)),
            f"measured peak {max(xs):.1f} GB x {PEAK_MARGIN} exceeds the {PEAK_CAP_GB:.0f} GB queue budget ({len(xs)} jobs): swap risk",
        )
    if want <= declared_gb:
        if max(xs) > declared_gb:
            return (
                declared_gb,
                f"measured peak {max(xs):.1f} GB is above the {declared_gb:.0f} GB declared and the queue budget ({len(xs)} jobs): swap risk",
            )
        if len(xs) >= MIN_SAMPLES and want < declared_gb:
            # enough history of this shape: the measured peak decides, not a catalog reservation sized before any run (s26-fn-moe2 12-13:
            # 101 GB catalog vs 66.3 GB peak over 16 jobs; free memory minus the 16 GB production reserve never reached 101 GB, so every
            # round waited for memory for 100 min with production stopped)
            return (
                float(want),
                f"measured peak {max(xs):.1f} GB x {PEAK_MARGIN} over {len(xs)} jobs (catalog {declared_gb:.0f} not needed)",
            )
        return (
            declared_gb,
            f"catalog reservation covers the measured peak {max(xs):.1f} GB ({len(xs)} jobs)",
        )
    return (
        float(want),
        f"measured peak {max(xs):.1f} GB x {PEAK_MARGIN} over {len(xs)} jobs (catalog {declared_gb:.0f})",
    )


def whole_job_timeout_min(
    arm_cells: list[list[str]],
    jobs: dict[str, list[float]],
    fallback_min: float,
    shape: dict | None = None,
) -> tuple[float, str] | None:
    """p95 of the same job shape x 1.3 (floor 3 min, never above ``fallback_min``), or None with fewer than ``MIN_SAMPLES`` samples."""
    xs = jobs.get(signature(arm_cells, shape)) or []
    if len(xs) < MIN_SAMPLES:
        return None
    t = max(FLOOR_MIN, p95(xs) * WHOLE_SAFETY / 60)
    return min(
        t, fallback_min
    ), f"whole-job p95 {p95(xs):.0f} s x {WHOLE_SAFETY} over {len(xs)} runs"


RECAL_FACTOR = 1.25  # new est_s = this x the median stored wall time of the cell
RECAL_FLOOR_S = 1.0


def recalibrate(
    est: dict[str, float], walls: dict[str, list[float]]
) -> dict[str, float]:
    """New est_s per cell: ceil(1.25 x median of its stored walls), never below 1 s; a cell with fewer than ``MIN_SAMPLES`` keeps its value."""
    out: dict[str, float] = {}
    for cell, cur in est.items():
        xs = walls.get(cell) or []
        if len(xs) < MIN_SAMPLES:
            out[cell] = cur
            continue
        s = sorted(xs)
        mid = len(s) // 2
        med = s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2
        out[cell] = max(RECAL_FLOOR_S, float(math.ceil(RECAL_FACTOR * med)))
    return out
