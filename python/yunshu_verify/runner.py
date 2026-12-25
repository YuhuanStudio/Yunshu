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
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from . import REPO_ROOT, executors, hostmem, reasoning_budget
from .executors import Ctx, Fail, Outcome
from .executors._heartbeat import heartbeat
from .spec import Cell

GREEN = ("PASS", "N/A", "EXCLUDED")
# no FAIL and no PASS: nothing was measured, so nothing passed (every verdict of the tool that could say PASS says this instead)
NOTHING = "NOTHING MEASURED"


def tally(statuses: Sequence[str]) -> dict[str, int]:
    """How many parts of a verdict ran (were judged), did not apply, were skipped (never ran), or broke before judging."""
    of = {
        "ran": ("PASS", "FAIL", "INCONCLUSIVE"),
        "na": ("N/A",),
        "skipped": ("NOT_RUN", "EXCLUDED", "WAIVED"),
        "infra": ("INFRA",),
    }
    return {k: sum(s in v for s in statuses) for k, v in of.items()}


def tally_line(statuses: Sequence[str], what: str = "cells") -> str:
    t = tally(statuses)
    return f"{what}: {t['ran']} ran, {t['na']} N/A, {t['skipped']} skipped" + (
        f", {t['infra']} infra" if t["infra"] else ""
    )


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
    cost: int | None = None,
) -> Plan:
    """Cells for one target (``inproc`` or ``server``), a tier and optional id globs; trait mismatches become N/A."""
    run, na = [], []
    for g in only or ():
        if not any(fnmatch.fnmatchcase(c.id, g) for c in cells):
            # a misspelled or retired cell id must not shrink the run silently (11-27: --only speed_concurrent2 ran nothing and the job still exited 0)
            raise SystemExit(
                f"yunshu-verify: --only {g!r} matches no cell id (known: {', '.join(sorted(c.id for c in cells)[:8])} ...)"
            )
    for c in cells:
        if (
            target not in c.target
            or (tier and tier not in c.tiers)
            or (cost is not None and c.cost > cost)
        ):
            continue
        if tier is None and c.tiers == ("ab",):
            # an A/B-only cell needs the arm harness (`yunshu-verify ab`); a plain run must not pick it up
            continue
        if only and not any(fnmatch.fnmatchcase(c.id, g) for g in only):
            continue
        if c.params.get("by_name") and c.id not in (only or ()):
            continue  # it takes more of the machine than a session declares: only when its own id is asked for
        if "tiny" in traits and c.cost > 1 and "server" in c.target:
            na.append(
                (
                    c,
                    "tier:t2 (a tiny checkpoint runs the cost 0 and 1 cells; this one needs the real model)",
                )
            )
            continue
        # `!speech` = the model must not have that trait (a chat model refuses audio, a speech model serves it)
        missing = [
            t
            for t in c.requires
            if (t[1:] in traits if t.startswith("!") else t not in traits)
        ]
        (na.append((c, f"trait:{missing[0]}")) if missing else run.append(c))
    return Plan(run, na)


def verdict(statuses: list[str], sessions: Sequence[str] = ()) -> str:
    """The run's verdict from its cell (and session) statuses; no cell at all is NOT_RUN, only N/A / excluded ones are
    NOTHING MEASURED, never PASS."""
    allst = [
        *statuses,
        *("INFRA" for s in sessions if s != "done"),
    ]  # a session that never finished is INFRA
    if not allst:
        return "NOT_RUN"
    for bad in ("FAIL", "INFRA", "INCONCLUSIVE", "NOT_RUN"):
        if bad in allst:
            return bad
    if not all(s in GREEN for s in statuses):
        return "INCONCLUSIVE"
    return "PASS" if "PASS" in statuses else NOTHING


PROCESS_SWAP_KINDS = (
    "memory_ladder",
    "long_ladder",
    "soak",
)  # cells whose claim includes "the server did not push its own pages to swap"
PROCESS_SWAP_LIMIT_MIB = 256.0


def process_compressed(client) -> int | None:
    """The server's own compressed bytes (``process.compressed_bytes`` of GET /v1/yunshu/memory: macOS TASK_VM_INFO, read in-process), None when the
    server does not report it."""
    try:
        r = client.get("/v1/yunshu/memory", timeout=30)
        v = (
            ((r.json() or {}).get("process") or {}).get("compressed_bytes")
            if r.status_code == 200
            else None
        )
        return int(v) if v is not None else None
    except Exception:  # an unreachable or older server: not measurable
        return None


def judge_process_swap(out: Outcome, before: int | None, after: int | None) -> Outcome:
    """Fail closed: growth over the limit is a FAIL naming the MiB; a value that cannot be read is INCONCLUSIVE, never a pass."""
    if before is None or after is None:
        return Outcome(
            "INCONCLUSIVE",
            [
                "per-process swap not measurable: GET /v1/yunshu/memory has no process.compressed_bytes (older server or non-macOS)",
                *out.reasons,
            ],
            out.metrics,
            out.evidence,
        )
    grew = (after - before) / 2**20
    out.metrics.append(
        {
            "name": "process_compressed_growth_mib",
            "value": round(grew, 1),
            "unit": "MiB",
            "kind": "memory",
        }
    )
    if grew > PROCESS_SWAP_LIMIT_MIB:
        return Outcome(
            "FAIL",
            [
                f"the server's own compressed memory grew {grew:.0f} MiB (limit {PROCESS_SWAP_LIMIT_MIB:.0f} MiB): its pages went to the compressor / swap",
                *out.reasons,
            ],
            out.metrics,
            out.evidence,
        )
    return out


def judge_known_gap(cell: Cell, ctx: Ctx, out: Outcome) -> Outcome:
    """A strict expected failure: the model lists ``cell:<id>`` in ``known_gaps`` (catalog). The cell's FAIL is then INCONCLUSIVE (a named engine
    gap, never green); its PASS is a FAIL: the gap closed, so the entry must go and the cell becomes required. INFRA and N/A are untouched."""
    gaps = (getattr(ctx, "model", None) or {}).get("known_gaps") or ()
    key = f"cell:{cell.id}"
    if key not in gaps:
        return out
    if out.status == "FAIL":
        return Outcome(
            "INCONCLUSIVE",
            [
                f"known gap ({key} in the model's known_gaps): "
                + "; ".join(out.reasons)[:500]
            ],
            out.metrics,
            out.evidence,
        )
    if out.status == "PASS":
        return Outcome(
            "FAIL",
            [
                f"XPASS: {key} is listed as a known gap but passed: remove it from the model's known_gaps in the catalog so the cell is required"
            ],
            out.metrics,
            out.evidence,
        )
    return out


def run_cell(cell: Cell, ctx: Ctx) -> tuple[Outcome, float]:
    t0 = time.monotonic()
    before = (
        process_compressed(ctx.client)
        if cell.kind in PROCESS_SWAP_KINDS and ctx.client is not None
        else None
    )
    ctx.notes["current_cell"] = (
        cell.id
    )  # diag.Recorder tags the engine numbers of this cell's requests
    # reasoning_budget: max_tokens_exact
    ctx.notes["current_cell_params"] = getattr(cell, "params", None) or {}
    ctx.notes["current_cell_kind"] = getattr(cell, "kind", "")
    ctx.notes.pop("budget_hits", None)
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
    out = reasoning_budget.judge(ctx.notes, out, Outcome)
    out = judge_known_gap(cell, ctx, out)
    if cell.kind in PROCESS_SWAP_KINDS and ctx.client is not None:
        after = process_compressed(ctx.client)
        if out.status == "PASS":
            out = judge_process_swap(out, before, after)
        elif (
            before is not None and after is not None
            # a cell that failed for another reason still reports what the server's own pages did
        ):
            out.metrics.append(
                {
                    "name": "process_compressed_growth_mib",
                    "value": round((after - before) / 2**20, 1),
                    "unit": "MiB",
                    "kind": "memory",
                }
            )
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
    run_id: str,
    session_id: str,
    model: str,
    cell: Cell,
    out: Outcome,
    wall: float,
    variant: str = "default",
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
    plan: Plan,
    ctx: Ctx,
    emit: Emit,
    *,
    run_id: str,
    session_id: str,
    model: str,
    variant: str = "default",
) -> list[str]:
    """Run every planned cell in order and emit its events; returns the statuses (N/A cells included)."""
    statuses = []
    for cell, trait in plan.na:
        for e in cell_events(
            run_id, session_id, model, cell, Outcome("N/A", [trait]), 0.0, variant
        ):
            emit(e)
        statuses.append("N/A")
    stopped: str | None = None
    for cell in plan.run:
        sample = (
            hostmem.sample()
        )  # M27: host swap and available memory before every cell
        history = ctx.notes.setdefault("hostmem", [])
        prev = history[-1] if history else None
        baseline = (
            history[0] if history else sample
        )  # the host's own state when the run began
        history.append({"cell": cell.id, **sample})
        stopped = stopped or hostmem.check(sample, prev, baseline=baseline)
        if (
            stopped
        ):  # swapping host: this and every later cell is INFRA, not a measurement
            out, wall = Outcome("INFRA", [stopped]), 0.0
        else:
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
