"""The runner core: pick cells, run each through its executor, turn every outcome into a stored event.

Fail-closed rules: a cell whose model lacks a required trait is ``N/A`` with the trait named (never skipped
silently); a failed check is ``FAIL``; any other exception is ``INFRA`` (the tool or environment, not the product);
a cell that never ran is ``NOT_RUN``. A run is green only when every planned cell is PASS or N/A.
"""

from __future__ import annotations

import fnmatch
import subprocess
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass

from . import REPO_ROOT, executors
from .executors import Ctx, Fail, Outcome
from .executors._heartbeat import heartbeat
from .spec import Cell

GREEN = ("PASS", "N/A", "EXCLUDED")
DRIFT = 1.5  # a cell slower than est_s * DRIFT + SLACK_S is reported as budget drift
SLACK_S = 2.0

Emit = Callable[[dict], None]


@dataclass(frozen=True)
class Plan:
    run: list[Cell]  # cells to execute
    na: list[tuple[Cell, str]]  # cells the model cannot run, with the missing trait


def select(
    cells: list[Cell],
    *,
    target: str,
    traits: set[str] | frozenset[str] = frozenset(),
    tier: str | None = None,
    only: list[str] | None = None,
) -> Plan:
    """Cells for one target (``inproc`` or ``server``), a tier and optional id globs; trait mismatches become N/A."""
    run, na = [], []
    for c in cells:
        if target not in c.target or (tier and tier not in c.tiers):
            continue
        if tier is None and c.tiers == ("ab",):
            continue  # an A/B-only cell needs the arm harness (`yunshu-verify ab`); a plain run must not pick it up
        if only and not any(fnmatch.fnmatchcase(c.id, g) for g in only):
            continue
        # `!speech` = the model must not have that trait (a chat model refuses audio, a speech model serves it)
        missing = [
            t
            for t in c.requires
            if (t[1:] in traits if t.startswith("!") else t not in traits)
        ]
        (na.append((c, f"trait:{missing[0]}")) if missing else run.append(c))
    return Plan(run, na)


def verdict(statuses: list[str], sessions: list[str] = ()) -> str:
    """The run's verdict from its cell (and session) statuses; nothing ran is NOT_RUN, never PASS."""
    allst = [
        *statuses,
        *("INFRA" for s in sessions if s != "done"),
    ]  # a session that never finished is INFRA
    if not allst:
        return "NOT_RUN"
    for bad in ("FAIL", "INFRA", "INCONCLUSIVE", "NOT_RUN"):
        if bad in allst:
            return bad
    return "PASS" if all(s in GREEN for s in statuses) else "INCONCLUSIVE"


def run_cell(cell: Cell, ctx: Ctx) -> tuple[Outcome, float]:
    t0 = time.monotonic()
    try:
        with heartbeat(ctx, cell.id):
            out = executors.executor(cell.kind)(cell, ctx) or Outcome()
    except Fail as exc:
        out = Outcome("FAIL", [str(exc)])
    except (
        Exception
    ) as exc:  # the tool or the environment, not a verdict on the product
        tb = traceback.extract_tb(exc.__traceback__)[-1]
        out = Outcome(
            "INFRA",
            [
                f"{type(exc).__name__}: {exc} ({tb.filename.rsplit('/', 1)[-1]}:{tb.lineno})"
            ],
        )
    wall = time.monotonic() - t0
    if out.status == "PASS" and wall > cell.est_s * DRIFT + SLACK_S:
        out.metrics.append(
            {
                "name": "budget_drift_s",
                "value": round(wall - cell.est_s, 2),
                "unit": "s",
                "kind": "drift",
            }
        )
    return out, wall


def cell_events(
    run_id: str, session_id: str, model: str, cell: Cell, out: Outcome, wall: float, variant: str = "default"
) -> list[dict]:
    ev = [
        {
            "t": "cell", "run_id": run_id, "cell_id": cell.id, "session_id": session_id, "model": model, "variant": variant,
            "status": out.status, "wall_s": round(wall, 3), "probes_json": out.evidence, "reasons": out.reasons,
        }
    ]  # fmt: skip
    ev += [
        {"t": "metric", "run_id": run_id, "cell_id": cell.id, **m} for m in out.metrics
    ]
    return ev


def execute(
    plan: Plan, ctx: Ctx, emit: Emit, *, run_id: str, session_id: str, model: str, variant: str = "default"
) -> list[str]:
    """Run every planned cell in order and emit its events; returns the statuses (N/A cells included)."""
    statuses = []
    for cell, trait in plan.na:
        for e in cell_events(
            run_id, session_id, model, cell, Outcome("N/A", [trait]), 0.0, variant
        ):
            emit(e)
        statuses.append("N/A")
    for cell in plan.run:
        out, wall = run_cell(cell, ctx)
        for e in cell_events(run_id, session_id, model, cell, out, wall, variant):
            emit(e)
        statuses.append(out.status)
    return statuses


def git_state() -> tuple[str, str, int]:
    def git(*a):
        return subprocess.run(
            ["git", *a], cwd=REPO_ROOT, capture_output=True, text=True
        ).stdout.strip()

    return (
        git("rev-parse", "HEAD"),
        git("rev-parse", "--abbrev-ref", "HEAD"),
        int(bool(git("status", "--porcelain", "--untracked-files=no"))),
    )


def new_run_id(sha: str, label: str) -> str:
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{sha[:8] or 'nogit'}-{label}"


def run_event(run_id: str, tier: str, device: str, started: float, **extra) -> dict:
    sha, branch, dirty = git_state()
    return {
        "t": "run",
        "run_id": run_id,
        "commit_sha": sha,
        "branch": branch,
        "tier": tier,
        "device": device,
        "started": started,
        "dirty": dirty,
        **extra,
    }
