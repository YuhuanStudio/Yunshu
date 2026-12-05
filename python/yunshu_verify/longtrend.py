"""The long trend run (base against candidate at 32K / 128K, 27B and Flash-Next) as one planned, bounded, resumable command.

The v5-longtrend runs took 1-3 h per round and arm, measured the same base again in every run, declared 70 GB for jobs that held 83-91 GB
(swapping) and gave no hint of the GPU time before they started. This wraps ``yunshu-verify ab`` with the defaults those runs needed:

- base reuse stays on (a base round already measured with the same fingerprint is not run again; ``plan`` counts what is stored);
- ``--chunk-min`` bounds every invocation, so the run is a chain of chunks resumed by the same command;
- the memory of a job is declared from the peaks of earlier jobs of the same shape (``abrun.job_mem_gb`` / ``jobest.measured_mem_gb``);
- the requested stages are merged: ``ttft-long`` is the first cell of ``long-speed`` and is never run as a second stage;
- ``plan`` prints the planned GPU minutes per model and in total before anything is submitted.

    python -m yunshu_verify.longtrend plan --base <ref> [--cand main]
    python -m yunshu_verify.longtrend run  --base <ref> [--cand main]      # submits detached, one run per model
"""

from __future__ import annotations

import argparse
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import REPO_ROOT, ab, basereuse, daily, jobest, paths, queue

MODELS = daily.MODELS
SUITES = ("long-speed",)
RUN: dict[str, Any] = {
    "long_pairs": 5,
    "priority": 1,
    "chunk_min": 120.0,
    "rounds": 4,
    "base_reuse_h": 24.0,
}
LOAD_S = 300  # fixed estimate of one arm's load when there is no history


def merge_suites(requested: tuple[str, ...] = SUITES) -> tuple[list[str], list[str]]:
    """(stages in run order, notes on what was merged). A stage whose cells are all in another requested stage is not run twice."""
    stages: list[str] = []
    for name in requested:
        stages += [s for s in ab.SUITES[name] if s not in stages]
    notes = []
    for s in list(stages):
        cells = set(ab.STAGES[s]["cells"])
        for o in stages:
            if o != s and cells and cells < set(ab.STAGES[o]["cells"]):
                stages.remove(s)
                notes.append(
                    f"{s} merged into {o}: its cells {sorted(cells)} are cells of {o}"
                )
                break
    return [s for s in ab.ORDER if s in stages], notes


def suite_arg(stages: list[str]) -> str:
    """The ``--suite`` value: the stage names (``ab`` accepts a comma list of stages and suites)."""
    return ",".join(stages)


def label(day: str, key: str) -> str:
    return f"longtrend-{key}-{day}"


def argv(
    key: str,
    base: str,
    cand: str,
    day: str,
    a: argparse.Namespace | None = None,
    stages: list[str] | None = None,
) -> list[str]:
    stages = stages or merge_suites()[0]
    cmd = [
        sys.executable, "-m", "yunshu_verify", "ab", "--base", base, "--cand", cand, "--model", MODELS[key], "--suite", suite_arg(stages),
        "--label", label(day, key), "--long-pairs", str(RUN["long_pairs"]), "--priority", str(RUN["priority"]),
        "--chunk-min", f"{getattr(a, 'chunk_min', None) or RUN['chunk_min']:g}", "--base-reuse-h", f"{RUN['base_reuse_h']:g}",
        "--allow-underpowered", "--detach",
    ]  # fmt: skip
    return cmd + (
        ["--results", str(a.results)]
        if a is not None and a.results != paths.RESULTS
        else []
    )


def round_cells(stages: list[str]) -> list[list[str]]:
    """Arm cell lists of one timing round (base and cand run the same cells)."""
    cells = [
        c for s in stages if ab.STAGES[s].get("timing") for c in ab.STAGES[s]["cells"]
    ]
    return [cells, list(cells)]


def round_min(
    results: Path, model: str, arm_cells: list[list[str]], declared_s: float
) -> tuple[float, str]:
    """GPU minutes of one round (both arms): the median of earlier clean jobs of the same shape, else the declared cell estimates."""
    xs = (
        jobest.job_history(results, model, timing=True).get(jobest.signature(arm_cells))
        or []
    )
    if len(xs) >= jobest.MIN_SAMPLES:
        return statistics.median(xs) / 60, f"median of {len(xs)} clean jobs"
    return declared_s / 60, "declared cell estimates (no clean history)"


def plan_model(
    results: Path,
    jobs_dir: Path,
    key: str,
    base_commit: str,
    stages: list[str],
    est_s: dict[str, float],
    catalog: dict,
    now: float | None = None,
) -> dict:
    """One model's plan: rounds, the rounds a stored base covers, GPU minutes, declared memory, chunks."""
    now = now or time.time()
    model = MODELS[key]
    arm_cells = round_cells(stages)
    declared_s = sum(
        est_s.get(c, 600.0) for cells in arm_cells for c in cells
    ) + LOAD_S * len(arm_cells)
    per_round, why = round_min(results, model, arm_cells, declared_s)
    rounds = RUN["rounds"]
    reused = (
        basereuse.stored_rounds(
            basereuse.ROOT,
            model,
            base_commit,
            arm_cells[0],
            now,
            RUN["base_reuse_h"] * 3600,
        )
        if base_commit
        else set()
    )
    reused = {r for r in reused if r < rounds}
    # a round whose base cells come from the store runs the candidate arm only: about half the job
    total = sum(per_round * (0.5 if r in reused else 1.0) for r in range(rounds))
    entry = catalog[model]
    mem, mem_why = jobest.measured_mem_gb(
        arm_cells,
        jobest.peak_history(results, jobs_dir, model, timing=True),
        queue.mem_gb(entry, None, True),
    )
    return {
        "model": model, "key": key, "rounds": rounds, "round_min": per_round, "round_min_why": why, "base_rounds_stored": sorted(reused),
        "gpu_min": total, "mem_gb": mem, "mem_why": mem_why, "chunks": max(1, math.ceil(total / RUN["chunk_min"])),
    }  # fmt: skip


def est_of_cells(stages: list[str]) -> dict[str, float]:
    from . import coverage as cov

    want = {c for s in stages for c in ab.STAGES[s]["cells"]}
    return {c.id: float(c.est_s or 600) for c in cov.load_specs() if c.id in want}


def render(plans: list[dict], notes: list[str], stages: list[str]) -> str:
    lines = [
        f"longtrend stages: {', '.join(stages)}"
        + "".join(f"\n  note: {n}" for n in notes)
    ]
    for p in plans:
        lines.append(
            f"{p['key']}: {p['model']}: {p['rounds']} rounds x {p['round_min']:.0f} GPU min ({p['round_min_why']}); base stored for rounds "
            f"{p['base_rounds_stored'] or 'none'}; about {p['gpu_min']:.0f} GPU min in {p['chunks']} chunk(s) of {RUN['chunk_min']:g}; "
            f"declares {p['mem_gb']:.0f} GB ({p['mem_why']})"
        )
    lines.append(
        f"total about {sum(p['gpu_min'] for p in plans):.0f} GPU min ({sum(p['gpu_min'] for p in plans) / 60:.1f} h)"
    )
    return "\n".join(lines)


def main(argv_: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("plan", "run"))
    ap.add_argument("--base", required=True)
    ap.add_argument("--cand", default="main")
    ap.add_argument("--models", default="27b,fn")
    ap.add_argument(
        "--suite",
        default=",".join(SUITES),
        help="suites to merge into one run (default long-speed)",
    )
    ap.add_argument("--chunk-min", type=float, default=None)
    ap.add_argument("--day", default=time.strftime("%m%d"))
    ap.add_argument("--results", type=Path, default=paths.RESULTS)
    a = ap.parse_args(argv_)
    from .gpuq import gpuq_dir
    from .sources.models import load_catalog

    keys = [k for k in a.models.split(",") if k in MODELS]
    if not keys:
        ap.error(f"--models: one of {','.join(MODELS)}")
    stages, notes = merge_suites(tuple(a.suite.split(",")))
    catalog = {e["id"]: e for e in load_catalog()}
    sha = subprocess.run(
        [
            "git",
            "-C",
            str(REPO_ROOT),
            "rev-parse",
            "--verify",
            "-q",
            f"{a.base}^{{commit}}",
        ],
        capture_output=True,
        text=True,
    ).stdout.strip()
    plans = [
        plan_model(
            a.results,
            gpuq_dir() / "jobs",
            k,
            sha,
            stages,
            est_of_cells(stages),
            catalog,
        )
        for k in keys
    ]
    print(render(plans, notes, stages))
    if a.cmd == "plan":
        return 0
    rc = 0
    for k in keys:
        r = subprocess.run(
            argv(k, a.base, a.cand, a.day, a, stages),
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        print(
            f"{k}: {'submitted' if r.returncode == 0 else 'FAILED rc ' + str(r.returncode)} {r.stdout.strip().splitlines()[-1:] or r.stderr[-200:]}"
        )
        rc = rc or r.returncode
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
