"""Model sessions through the GPU queue: one gpuq job per session, every cell of that model inside it.

``submit`` builds the session command (``yunshu-verify session --events FILE``), queues it with the queue's own client
(``yunshu_verify.gpuq.Gpuq``), waits for it and ingests the events it wrote. The
fail-closed rules are the old harness's, applied to the whole session:

* a job that ended without the closing ``complete`` record (killed, timed out, preempted, crashed) is resubmitted once
  and resumed from the first unfinished cell, which costs one more load (recorded as ``resume_cost_s``); a session that
  still does not complete leaves its remaining cells ``NOT_RUN`` and the session ``INFRA``;
* a ``--timing`` session is queued with ``--quiet`` (it waits for a quiet CPU) and a job gpuq latched as contended makes
  every ``timing = true`` cell that passed ``INCONCLUSIVE`` (never PASS);
* the measured GPU seconds (wall time of the job minus paused time) are stored on the session; a session slower than
  its estimate x ``DRIFT`` is reported as budget drift, and one over its tier's GPU-minute cap makes the run
  ``INCONCLUSIVE``.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from . import REPO_ROOT, paths, runner
from .session import cfg_hash, group_by_env, model_dirs, resolve_model_dir
from .spec import Cell
from .target import load_timeout

TIER_CAP_GPU_MIN = {
    # a multi-group model (27B: 5 restart-class groups, one load each) ran 7 min uncontended; 12 min timed out under load
    "quick": 20,
    "merge": 45,
    "release": 150,
    "nightly": 120,
    "bringup": 25,
}
DRIFT = 1.5
STALL_MIN = 15
ATTEMPTS = 2  # first run plus one resume


TREE: Path | None = (
    # the frozen tree a queued session runs from (set by `snapshot_tree`); None: this checkout
    None
)
SNAPSHOTS = paths.SNAPSHOTS
SNAPSHOT_KEEP_S = 3 * 86400


def _tree_at(d: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()


def snapshot_tree(log: Callable[[str], None] = print) -> Path:
    """A detached worktree of HEAD under ``SNAPSHOTS``: a queued session runs from it, so edits to this checkout while the
    job waits (or runs) cannot mix two trees in one server. Uncommitted changes are not in it (said out loud)."""
    git = ["git", "-C", str(REPO_ROOT)]
    sha = subprocess.run(
        [*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = subprocess.run(
        [*git, "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    if dirty:
        log(
            f"snapshot {sha[:10]}: uncommitted tracked changes are NOT in the tree the session runs"
        )
    d = SNAPSHOTS / sha[:12]
    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    with (
        (SNAPSHOTS / ".lock").open("a") as lock
        # one creator per tree: the others wait for a finished checkout (a loser that looked at a half-built tree failed three submits in a row)
    ):
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not d.exists():
            r = subprocess.run(
                [*git, "worktree", "add", "--detach", str(d), sha],
                capture_output=True,
                text=True,
            )
            if (
                r.returncode != 0 and _tree_at(d) != sha
                # an older unlocked creator may still have made it: accepted when it is really at sha
            ):
                raise subprocess.CalledProcessError(
                    r.returncode, r.args, r.stdout, r.stderr
                )
        else:
            at = subprocess.run(
                ["git", "-C", str(d), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
            ).stdout.strip()
            if at != sha:
                raise RuntimeError(
                    f"snapshot {d} is at {at[:12] or '?'}, not {sha[:12]}"
                )
    now = time.time()
    for old in (
        SNAPSHOTS.iterdir()
    ):  # keep the recent ones: a queued job may still need an earlier tree
        if (
            old != d
            and not old.name.startswith(".")
            and now - old.stat().st_mtime > SNAPSHOT_KEEP_S
        ):
            subprocess.run(
                [*git, "worktree", "remove", "--force", str(old)],
                capture_output=True,
                text=True,
            )
    os.utime(d)
    return d


def gpuq_client():
    """The queue client (``yunshu_verify.gpuq``)."""
    from .gpuq import Gpuq

    return Gpuq()


def estimate_s(cells: list[Cell], load_s: float) -> float:
    return load_s + sum(c.est_s for c in cells)


# a job that pushed more than 1 GB of its own memory to swap, or a host whose swap grew by more than that during it, did not measure memory or speed
SWAP_LIMIT_MB = 1000.0
SWAP_KINDS = (
    "memory_ladder",
    "long_ladder",
    "apc_fork_below_tip",
    "speed",
    "soak",
    "round_profile",
)


def swap_reasons(job: dict) -> list[str]:
    """Why a job's memory / ladder / speed verdicts cannot stand: its own swap (``job_swap_mb``) or the host's swap growth (``swap_mb``) above 1 GB, with the value named; an unreadable value is a reason too (fail closed)."""
    out = []
    for key, label in (
        ("job_swap_mb", "the job's own swap"),
        ("swap_mb", "host swap growth during the job"),
    ):
        v = job.get(key)
        if v is None:
            if key == "job_swap_mb" and job.get("state") in ("done", "failed"):
                out.append(f"{label} was unreadable (job_swap_mb is null)")
        elif v > SWAP_LIMIT_MB:
            out.append(
                f"{label} was {v:.0f} MB, above the {SWAP_LIMIT_MB:.0f} MB limit"
            )
    return out


def job_gpu_s(job: dict) -> float:
    """Seconds the job held the GPU: started to ended, minus the intervals gpuq paused it."""
    if not job.get("started") or not job.get("ended"):
        return 0.0
    paused = 0.0
    for a, b in (
        job.get("pauses") or []
    ):  # [start, end]; an open pause lasts to the end of the job
        b = job["ended"] if b is None else b
        if a and b > a:
            paused += b - a
    return cast("float", max(0.0, job["ended"] - job["started"] - paused))


def session_argv(
    entry: dict,
    run_id: str,
    events: Path,
    tier: str | None,
    only: list[str],
    models_dir: str | None,
    resume: bool,
    record_golden: bool = False,
    cost: int | None = None,
) -> list[str]:
    tree = TREE or REPO_ROOT
    cmd = ["env", f"PYTHONPATH={tree / 'python'}:{tree}", sys.executable, "-m", "yunshu_verify", "session",
           "--model", entry["id"], "--run-id", run_id, "--events", str(events)]  # fmt: skip
    if tier:
        cmd += ["--tier", tier]
    for g in only:
        cmd += ["--only", g]
    if models_dir:
        cmd += ["--models-dir", models_dir]
    if resume:
        cmd += ["--skip-done"]
    if record_golden:
        cmd += ["--record-golden"]
    if cost is not None:
        cmd += ["--cost", str(cost)]
    return cmd


def read_events(path: Path) -> list[dict]:
    out = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue  # a torn last line of a killed job is not evidence
            if isinstance(ev, dict) and "t" in ev:
                out.append(ev)
    return out


def read_events_any(path: Path) -> list[dict]:
    """The JSON rows of a job's output file (rows without a ``t`` key too: a capture job's own records)."""
    out = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                out.append(row)
    return out


def complete(events: list[dict]) -> bool:
    return any(e.get("t") == "complete" and e.get("complete") is True for e in events)


def judge_timing(
    statuses: dict[str, str], timing_cells: set[str], contended: bool
) -> dict[str, str]:
    """Contended jobs lose their timing verdicts: a PASS of a ``timing`` cell becomes INCONCLUSIVE."""
    if not contended:
        return statuses
    return {
        c: ("INCONCLUSIVE" if s == "PASS" and c in timing_cells else s)
        for c, s in statuses.items()
    }


def _load_estimate(entry: dict, models_dir: str | None) -> float:
    try:
        return (
            load_timeout(resolve_model_dir(entry, model_dirs(models_dir))) / 3
        )  # readiness budget is 3x a typical load
    except FileNotFoundError:
        return 120.0


# rungs above the model window are N/A by the card; no catalog model here serves more
LONG_WINDOW_CAP = 262144
# KV cache and prefill workspace of a 128K context on top of the weights, when the catalog has no measurement
LONG_HEADROOM_GB = 24.0


LONG_RUNG = 32768  # a ladder rung at or above this is a long-context session
BASE_RUNG = 131072  # the context LONG_HEADROOM_GB covers


# a single long prefill (no rungs) and the param that holds its prompt size
LONG_PROMPT_CELLS = {"apc_fork_below_tip": "tokens"}


def max_rung(cells) -> int:
    """The largest context a session's ladder cells (``rungs``) or long prompt cells (``LONG_PROMPT_CELLS``) can reach; 0 when none is a long-context cell."""
    top = 0
    for c in cells:
        if c.kind in ("long_ladder", "memory_ladder"):
            top = max(top, *[int(r) for r in c.params.get("rungs", [])], 0)
        elif c.kind in LONG_PROMPT_CELLS:
            top = max(top, int(c.params.get(LONG_PROMPT_CELLS[c.kind], 0)))
    return top if top >= LONG_RUNG else 0


def mem_gb(
    entry: dict, models_dir: str | None, long: bool = False, rung: int = 0
) -> float:
    """The gpuq memory reservation of a session: the catalog's measured ``mem_gb``, else weights x 1.2 + 8 GiB. A long-context session
    (``long``: 32K-128K rungs) reserves the catalog's measured ``mem_gb_long`` (the peak at 128K), else the plain reservation plus
    ``LONG_HEADROOM_GB``: a 0.8B model measured 30.7 GB at 128K against a 10 GB reservation."""
    long = long or rung >= LONG_RUNG
    if long and entry.get("mem_gb_long") and rung <= BASE_RUNG:
        return float(entry["mem_gb_long"])
    if entry.get("mem_gb"):
        base = float(entry["mem_gb"])
    else:
        d = resolve_model_dir(entry, model_dirs(models_dir))
        gib = sum(f.stat().st_size for f in d.glob("*.safetensors")) / 2**30
        base = float(math.ceil(gib * 1.2 + 8))
    if not long:
        return base
    # headroom grows with the deepest rung (a 2B ladder to 256K peaked at 59 GiB against a 14 GiB reservation); capped by the gpuq budget
    return min(
        100.0,
        base + LONG_HEADROOM_GB * max(1.0, min(rung, LONG_WINDOW_CAP) / BASE_RUNG),
    )


def session_label(label: str | None, model_id: str, run_id: str) -> str:
    """The gpuq label of a session job: ``<label>-<model>`` when the owner named the run (``--label``, e.g. ``verify2-...`` so the queue shows whose job
    it is), else the model and the tail of the run id."""
    return f"{label}-{model_id}" if label else f"verify-{model_id}-{run_id[-24:]}"


def submit_session(
    entry: dict,
    plan: runner.Plan,
    emit: Callable[[dict], None],
    *,
    run_id: str,
    spool: Path,
    tier: str | None,
    only: list[str],
    models_dir: str | None = None,
    priority: int = 3,
    timing: bool = False,
    record_golden: bool = False,
    cost: int | None = None,
    label: str | None = None,
    gq=None,
    log: Callable[[str], None] = print,
) -> tuple[list[str], float]:
    """Queue, wait and ingest one model's session. Returns (cell statuses, gpu seconds of all attempts)."""
    gq = gq or gpuq_client()
    groups = group_by_env(plan.run)
    env = next(
        iter(groups),
        (),
        # one job runs every restart-class group one after another (`session.run_model`): one load per group
    )
    if len(groups) > 1:
        env = tuple(sorted(groups))
    sid = f"{run_id}/{entry['id']}/{cfg_hash(env)}"
    events_file = spool / f"{run_id}.{entry['id']}.events.jsonl"
    events_file.parent.mkdir(parents=True, exist_ok=True)
    events_file.touch()  # gpuq's preflight wants every path of the command to exist
    load_s = _load_estimate(entry, models_dir)
    est = estimate_s(plan.run, load_s * max(1, len(groups)))
    cap = tier_cap_min(entry, tier)
    timeout_min = min(float(cap), max(5.0, math.ceil((est * DRIFT + load_s) / 60)))
    gpu_s = wall0 = 0.0
    swap_bad: list[str] = []
    attempts, resume_cost = 0, 0.0
    contended = False
    job_id = ""
    t_submit = time.time()
    while attempts < ATTEMPTS:
        attempts += 1
        jid = gq.submit(
            session_label(label, entry["id"], run_id), session_argv(entry, run_id, events_file, tier, only, models_dir, attempts > 1, record_golden, cost),
            timeout_min=timeout_min, mem_gb=mem_gb(entry, models_dir, rung=max_rung(plan.run)), stall_min=STALL_MIN, priority=priority, quiet=timing,
            out=events_file, expect_complete=True, cwd=TREE or REPO_ROOT,
        )  # fmt: skip
        log(
            f"queued {jid} (attempt {attempts}, timeout {timeout_min:.0f} min, priority {priority}{', quiet' if timing else ''})"
        )
        job = gq.wait(jid)
        job_id = job.id
        gpu_s += job_gpu_s(job.d)
        contended = contended or bool(job.contended)
        swap_bad += [f"job {job.id}: {r}" for r in swap_reasons(job.d)]
        if complete(read_events(events_file)):
            break
        resume_cost += _first_load_s(read_events(events_file))
        log(
            f"job {job.id} ended {job.state} rc={job.rc} without a complete record: {gq.log_tail(job.id, 6)}"
        )
    wall0 = time.time() - t_submit
    evs = read_events(events_file)
    done = complete(evs)
    timing_cells = {c.id for c in plan.run if c.timing}
    seen: dict[str, str] = {}
    out_events: list[dict] = []
    for e in evs:
        if e["t"] in ("session", "complete"):
            continue
        if e["t"] == "cell":
            seen[e["cell_id"]] = e["status"]
        out_events.append(e)
    final = judge_timing(seen, timing_cells, contended)
    swap_kinds = {c.id for c in plan.run if c.kind in SWAP_KINDS}
    for e in out_events:
        if (
            swap_bad
            and e["t"] == "cell"
            and e["cell_id"] in swap_kinds
            and final.get(e["cell_id"]) == "PASS"
        ):
            # machine-wide swap is a diagnostic (user 11-17): other processes' pages may be what swapped. The cell's verdict stays; the server's
            # own compressed memory (process.compressed_bytes) is what memory / ladder / soak cells judge, in runner.run_cell.
            e["reasons"] = [
                *(e.get("reasons") or []),
                "WARN: "
                + "; ".join(swap_bad)
                + " (machine-wide: not necessarily this server's pages)",
            ]
    for e in out_events:
        if e["t"] == "cell" and final.get(e["cell_id"]) != e["status"]:
            e = {**e, "status": final[e["cell_id"]], "reasons": [*(e.get("reasons") or []), f"job {job_id} was CPU-contended: timing not trusted"]}  # fmt: skip
        emit(e)
    statuses = list(final.values())
    for c in plan.run:
        if c.id not in seen:
            for e in runner.cell_events(
                run_id,
                sid,
                entry["id"],
                c,
                runner_outcome("NOT_RUN", "session did not complete this cell"),
                0.0,
            ):
                emit(e)
            statuses.append("NOT_RUN")
    load_real = next(
        (
            e.get("load_s")
            for e in reversed(evs)
            if e.get("t") == "session" and e.get("load_s")
        ),
        None,
    )
    last_status: dict[str, Any] = {}
    for e in evs:
        if e.get("t") == "session":
            last_status[e.get("session_id", "")] = e.get("status")
    inner = (
        "done"
        if last_status and all(v == "done" for v in last_status.values())
        else None
    )
    done = (
        done and inner == "done"
    )  # the job reached its end, but did the server come up and finish its cells?
    emit({"t": "session", "session_id": sid, "run_id": run_id, "model": entry["id"], "cfg_hash": cfg_hash(env), "loads": attempts * max(1, len(groups)),
          "reloads": 0, "load_s": load_real, "gpu_s": round(gpu_s, 1), "status": "done" if done else "INFRA"})  # fmt: skip
    emit(
        {
            "t": "metric",
            "run_id": run_id,
            "cell_id": f"session:{entry['id']}",
            "name": "gpu_s",
            "value": round(gpu_s, 1),
            "unit": "s",
            "kind": "budget",
        }
    )
    emit(
        {
            "t": "metric",
            "run_id": run_id,
            "cell_id": f"session:{entry['id']}",
            "name": "wall_s",
            "value": round(wall0, 1),
            "unit": "s",
            "kind": "budget",
        }
    )
    if resume_cost:
        emit(
            {
                "t": "metric",
                "run_id": run_id,
                "cell_id": f"session:{entry['id']}",
                "name": "resume_cost_s",
                "value": round(resume_cost, 1),
                "unit": "s",
                "kind": "budget",
            }
        )
    if gpu_s > est * DRIFT:
        emit(
            {
                "t": "metric",
                "run_id": run_id,
                "cell_id": f"session:{entry['id']}",
                "name": "budget_drift_s",
                "value": round(gpu_s - est, 1),
                "unit": "s",
                "kind": "drift",
            }
        )
    log(
        f"session {entry['id']}: gpu {gpu_s / 60:.1f} min, wall {wall0 / 60:.1f} min (estimate {est / 60:.1f}), loads {attempts}, load {load_real if load_real is not None else 'n/a'} s"
    )
    return statuses, gpu_s


def _first_load_s(evs: list[dict]) -> float:
    return float(
        next(
            (
                e.get("load_s")
                for e in evs
                if e.get("t") == "session" and e.get("load_s")
            ),
            0.0,
        )
        or 0.0
    )


def runner_outcome(status: str, reason: str):
    from .executors import Outcome

    return Outcome(status, [reason])


def tier_cap_min(entry: dict | None, tier: str | None) -> float:
    """The GPU-minute cap of a tier's session for one model: the tier's cap, except that a catalog row may declare ``bringup_timeout_min`` for the bringup tier (a first
    bringup loads 20 GB and walks the memory ladder: Inkling-2-Mini timed out at the global 25 min inside memory_ladder). Per model, never a global raise; a value below the
    tier's own cap is ignored."""
    cap = float(TIER_CAP_GPU_MIN.get(tier or "merge", 45))
    if tier == "bringup" and entry and entry.get("bringup_timeout_min"):
        cap = max(cap, float(entry["bringup_timeout_min"]))
    return cap


def over_budget(gpu_s: float, tier: str | None, entry: dict | None = None) -> bool:
    return gpu_s > tier_cap_min(entry, tier) * 60
