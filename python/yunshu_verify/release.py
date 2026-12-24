"""``yunshu-verify release``: the release tier as one resumable plan (MS-136). Pure planning (no MLX, no GPU): the plan is a list of jobs, each
a command the tool already has (``gpu --tier release`` for a model's session, ``gate --stages`` for the installed-binary stages); the
state file records each job's outcome so a rerun skips what passed on this tree and continues from the first one that did not.

Focus checks (what MS-136 names) are mapped to cell globs of a model's release-tier plan or to a gate stage; the planner fails closed:
a focus check that no selected cell / stage covers is an error, never a silent gap.
"""

from __future__ import annotations

import fnmatch
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

from . import coverage as cov
from . import queue, runner
from .sources.models import load_catalog

M27B, FLASHNEXT, Q2B, GEMMA, ASR = (
    "qwen3.8-27b-oq4e-mtp",
    "qwen3.8-flash-next-oq2.5e-mtp",
    "qwen3.5-2b-mlx-bf16",
    "gemma-4-e4b-it-bf16",
    "qwen3-asr-1.7b-bf16",
)

# (name, model, cell globs): each glob must match at least one release-tier cell of the model's plan
FOCUS_CELLS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("asr-corrupt-wav", ASR, ("transcription_refuses_corrupt_wav",)),
    ("2b-needle", Q2B, ("quality_needle",)),
    ("gemma-mcp", GEMMA, ("mcp_client_stdio", "mcp_connector_fake_server")),
    ("flashnext-wired-engagement", FLASHNEXT, ("engaged_flash_next_wired_and_stream",)),
    ("27b-soak-p99", M27B, ("soak_mixed",)),
)
# (name, gate stages): the installed-binary stages that carry the 27B deploy checklist and the soak p99 over the served route
FOCUS_GATE: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("27b-deploy-checklist", ("serve-27b",)),
    ("27b-soak-p99-served", ("soak-realistic",)),
)
GATE_JOB_STAGES = ("serve-27b", "soak-realistic")
# cheap first: a failure there costs the least GPU
FOCUS_MODELS = (ASR, Q2B, GEMMA, FLASHNEXT, M27B)
STATUS = ("pending", "running", "passed", "failed")


@dataclass
class Job:
    id: str
    kind: str  # "session" | "gate"
    model: str
    argv: list[str]
    est_min: float
    mem_gb: float
    # release-tier cell ids the job runs (session) or the gate stages
    cells: list[str] = field(default_factory=list)
    model_only: int = 0  # cells that need the served model (cost 2)
    focus: list[str] = field(default_factory=list)


@dataclass
class Plan:
    tree: str
    jobs: list[Job]
    problems: list[str]

    @property
    def est_min(self) -> float:
        return sum(j.est_min for j in self.jobs)

    @property
    def peak_mem_gb(self) -> float:
        # jobs run one after the other
        return max((j.mem_gb for j in self.jobs), default=0.0)


def _gate_table() -> dict[str, tuple[str, float, int, int]]:
    from . import gate

    return gate.GATE_STAGES


def build_plan(
    tree: str,
    *,
    models: str = "focus",
    priority: int = 0,
    label: str = "rel",
    models_dir: str | None = None,
    results: str | None = None,
    catalog: list[dict] | None = None,
    cells: list | None = None,
    load_est: Callable[[dict, str | None], float] | None = None,
    mem_of: Callable[[dict, str | None], float] | None = None,
    gate_table: dict[str, tuple[str, float, int, int]] | None = None,
    python: str | None = None,
) -> Plan:
    """The release plan of one tree. ``models``: ``focus`` (the five of MS-136) or ``all`` (every M5 catalog model with release cells)."""
    cat = {e["id"]: e for e in (catalog if catalog is not None else load_catalog())}
    cells = cells if cells is not None else cov.load_specs()
    load_est = load_est or queue._load_estimate
    mem_of = mem_of or (lambda e, d: queue.mem_gb(e, d, False))
    gates = gate_table if gate_table is not None else _gate_table()
    py = python or sys.executable
    problems: list[str] = []
    ids = list(FOCUS_MODELS)
    if models == "all":
        ids += sorted(
            i
            for i, e in cat.items()
            if i not in ids
            and "m5" in e.get("devices", ())
            and "tiny" not in e.get("traits", ())
        )
    elif models != "focus":
        problems.append(f"--models is focus or all, not {models!r}")
    jobs: list[Job] = []
    covered: dict[str, list[str]] = {}
    for mid in ids:
        entry = cat.get(mid)
        if entry is None:
            if mid in FOCUS_MODELS:
                problems.append(f"focus model {mid} is not in the catalog")
            continue
        if "m5" not in entry.get("devices", ()):
            problems.append(f"{mid}: not an M5 model (devices {entry.get('devices')})")
            continue
        plan = runner.select(
            cells,
            target="server",
            traits=frozenset(entry.get("traits", ())),
            tier="release",
            only=[],
        )
        if not plan.run:
            if mid in FOCUS_MODELS:
                problems.append(f"{mid}: no release-tier cell selected")
            continue
        got = [c.id for c in plan.run]
        for name, m, globs in FOCUS_CELLS:
            if m != mid:
                continue
            miss = [g for g in globs if not any(fnmatch.fnmatch(c, g) for c in got)]
            if miss:
                problems.append(
                    f"focus check {name}: no release-tier cell of {mid} matches {miss}"
                )
            else:
                covered.setdefault(mid, []).append(name)
        est = queue.estimate_s(plan.run, load_est(entry, models_dir)) / 60
        jobs.append(
            Job(
                id=f"session:{mid}",
                kind="session",
                model=mid,
                argv=[
                    py,
                    "-m",
                    "yunshu_verify",
                    "gpu",
                    "--tier",
                    "release",
                    "--model",
                    mid,
                    "--priority",
                    str(priority),
                    "--label",
                    f"{label}-{mid.split('-')[0]}-{mid[:24]}",
                    *(["--models-dir", models_dir] if models_dir else []),
                    *(["--results", results] if results else []),
                ],
                est_min=round(est, 1),
                mem_gb=float(mem_of(entry, models_dir)),
                cells=got,
                model_only=sum(1 for c in plan.run if c.cost == 2),
                focus=covered.get(mid, []),
            )
        )
    missing_stage = [s for s in GATE_JOB_STAGES if s not in gates]
    if missing_stage:
        problems.append(f"gate stage {missing_stage} is not in gate_stages.toml")
    else:
        for name, stages in FOCUS_GATE:
            if not set(stages) <= set(GATE_JOB_STAGES):
                problems.append(
                    f"focus check {name}: stages {stages} are not in the release gate job"
                )
        timeout = sum(gates[s][1] for s in GATE_JOB_STAGES)
        jobs.append(
            Job(
                id="gate:" + "+".join(GATE_JOB_STAGES),
                kind="gate",
                model=M27B,
                argv=[
                    py,
                    "-m",
                    "yunshu_verify",
                    "gate",
                    "--stages",
                    ",".join(GATE_JOB_STAGES),
                    "--priority",
                    str(priority),
                    "--label-prefix",
                    label,
                ],
                est_min=float(timeout),  # an upper bound: the stages' declared timeouts
                mem_gb=float(max(gates[s][2] for s in GATE_JOB_STAGES)),
                cells=list(GATE_JOB_STAGES),
                focus=[n for n, _ in FOCUS_GATE],
            )
        )
    return Plan(tree=tree, jobs=jobs, problems=problems)


def render(plan: Plan) -> list[str]:
    out = [
        f"release plan for tree {plan.tree[:12]}: {len(plan.jobs)} job(s), ~{plan.est_min:.0f} GPU min (gate stages: their timeouts), peak memory {plan.peak_mem_gb:g} GB"
    ]
    out.append(
        f"{'job':<46}{'GPU min':>9}{'mem GB':>8}{'cells':>7}{'model-only':>11}  focus"
    )
    for j in plan.jobs:
        out.append(
            f"{j.id:<46}{j.est_min:>9.0f}{j.mem_gb:>8g}{len(j.cells):>7}{j.model_only:>11}  {', '.join(j.focus) or '-'}"
        )
    out += [f"PROBLEM {p}" for p in plan.problems]
    return out


# -- state (resume)
def state_path(root: Path, tree: str) -> Path:
    return root / "release" / f"rel-{tree[:12]}" / "state.json"


def read_state(path: Path) -> dict[str, Any]:
    try:
        return cast(dict[str, Any], json.loads(path.read_text()))
    except (OSError, ValueError):
        return {"jobs": {}}


def write_state(path: Path, st: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(st, indent=1, sort_keys=True, default=str))
    os.replace(tmp, path)


def plan_digest(plan: Plan) -> str:
    """What a recorded pass is a pass OF: the jobs, their cells and the model / results dirs. Priority and label do not change the evidence."""
    import hashlib

    def argv(j: Job) -> list[str]:
        out, skip = [], False
        for a in j.argv:
            if skip:
                skip = False
            elif a in ("--priority", "--label", "--label-prefix"):
                skip = True
            else:
                out.append(a)
        return out

    rows = [[j.id, j.kind, j.model, j.cells, argv(j)] for j in plan.jobs]
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()[:16]


def pending(plan: Plan, st: dict, retry_failed: bool = False) -> list[Job]:
    """Jobs still to run: everything not passed on this tree (a failed one only with ``retry_failed``, else it blocks the run)."""
    out = []
    for j in plan.jobs:
        s = (st.get("jobs", {}).get(j.id) or {}).get("status", "pending")
        if s == "passed" or (s == "failed" and not retry_failed):
            continue
        out.append(j)
    return out


def run_plan(
    plan: Plan,
    state_file: Path,
    run_job: Callable[[Job], tuple[int, str]],
    *,
    retry_failed: bool = False,
    waive: dict[str, str] | None = None,
    waived_by: str = "",
    log: Callable[[str], None] = print,
) -> int:
    """Run the pending jobs in order, persisting after each; 0 when every job passed, 1 when one failed, 2 on a plan problem. A failed job
    stops nothing that is independent: the rest still run (their evidence is wanted), but the exit code stays 1."""
    if plan.problems:
        log("plan has problems; nothing was run")
        return 2
    waive = dict(waive or {})
    unknown = sorted(set(waive) - {j.id for j in plan.jobs})
    if unknown:
        log(f"cannot waive a job that is not in the plan: {unknown}; nothing was run")
        return 2
    if waive and (not waived_by.strip() or not all(v.strip() for v in waive.values())):
        log("a waiver needs a reason and who grants it; nothing was run")
        return 2
    st = read_state(state_file)
    digest = plan_digest(plan)
    # another --models / --results / cell set on the same sha: those passes prove another plan
    if st.get("jobs") and st.get("plan") != digest:
        log(
            "the plan differs from the recorded one (models / cells / dirs); earlier passes are discarded"
        )
        st = {"jobs": {}}
    st.setdefault("jobs", {})
    st.update(tree=plan.tree, plan=digest)
    for j in plan.jobs:
        rec = st["jobs"].get(j.id) or {}
        # an interrupted run: the job's own resume (gpuq job / gate stage persistence) takes over
        if rec.get("status") == "running":
            rec["status"] = "pending"
            st["jobs"][j.id] = rec
    # a waiver holds for the run that states it: without --waive the job is run again
    for jid, rec in list(st["jobs"].items()):
        if rec.get("status") == "waived" and jid not in waive:
            del st["jobs"][jid]
    for jid, reason in waive.items():
        if (st["jobs"].get(jid) or {}).get("status") != "passed":
            st["jobs"][jid] = {"status": "waived", "reason": reason, "by": waived_by}
    write_state(state_file, st)
    todo = [j for j in pending(plan, st, retry_failed) if j.id not in waive]
    skipped = [j.id for j in plan.jobs if j not in todo]
    for jid in skipped:
        log(f"{jid}: {st['jobs'].get(jid, {}).get('status')} on this tree, skipped")
    for j in todo:
        st["jobs"][j.id] = {
            "status": "running",
            "started": time.time(),
            "est_min": j.est_min,
        }
        write_state(state_file, st)
        log(f"{j.id}: running (~{j.est_min:.0f} min, {j.mem_gb:g} GB)")
        rc, note = run_job(j)
        st["jobs"][j.id] = {
            **st["jobs"][j.id],
            "status": "passed" if rc == 0 else "failed",
            "rc": rc,
            "note": note,
            "ended": time.time(),
        }
        write_state(state_file, st)
        log(f"{j.id}: {st['jobs'][j.id]['status']} (rc {rc}) {note}")
    failed = [
        j.id for j in plan.jobs if st["jobs"].get(j.id, {}).get("status") == "failed"
    ]
    waived = [
        j.id for j in plan.jobs if st["jobs"].get(j.id, {}).get("status") == "waived"
    ]
    unfinished = [
        j.id
        for j in plan.jobs
        if st["jobs"].get(j.id, {}).get("status") != "passed"
        and j.id not in failed
        and j.id not in waived
    ]
    passed = len(plan.jobs) - len(failed) - len(unfinished) - len(waived)
    if failed or unfinished:
        st["overall"] = "FAIL"
    else:
        st["overall"] = "PASS" if passed else runner.NOTHING
    st["counts"] = {
        "ran": passed + len(failed),
        "skipped": len(waived) + len(unfinished),
    }
    write_state(state_file, st)
    log(
        f"release {st['overall']}: {passed}/{len(plan.jobs)} passed, {len(waived)} waived, {len(unfinished)} unfinished"
        + (f"; failed {failed}" if failed else "")
    )
    for jid in waived:
        rec = st["jobs"][jid]
        log(f"WAIVED, not checked: {jid}: {rec['reason']} (by {rec['by']})")
    return 0 if st["overall"] == "PASS" else 1


def subprocess_runner(logdir: Path) -> Callable[[Job], tuple[int, str]]:
    def go(job: Job) -> tuple[int, str]:
        logdir.mkdir(parents=True, exist_ok=True)
        f = logdir / (job.id.replace(":", "_").replace("+", "_") + ".log")
        with f.open("a") as fh:
            rc = subprocess.run(
                job.argv, stdout=fh, stderr=subprocess.STDOUT, check=False
            ).returncode
        return rc, f"log {f}"

    return go


def as_json(plan: Plan) -> str:
    return json.dumps(
        {
            "tree": plan.tree,
            "est_min": plan.est_min,
            "peak_mem_gb": plan.peak_mem_gb,
            "problems": plan.problems,
            "jobs": [asdict(j) for j in plan.jobs],
        },
        indent=1,
    )
