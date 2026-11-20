"""``yunshu-verify compare --batch B1|B2|B4``: one fair competitor comparison batch as ONE gpuq job.

``scripts/research/fullcmp_run.py`` plans a batch and submits its own gpuq job per slot, so run through the queue
it would nest queues. This module queues one job whose command is that driver with ``--inline``: the driver runs
each planned job's own command inside this job, one after another (same argv, env, output files and audit). The
driver's fair-fresh rules (latest competitor releases, interleaved reps, rep 3 by rule) are not changed here.

Judgement, fail closed. INFRA: the job did not finish cleanly (not done, nonzero rc) or its log has no completion
line. FAIL: a planned record is missing (the audit manifest's cells x reps, each complete in its raw file) or the
driver's audit (``fullcmp_audit.py``, run through ``fullcmp_run.run_audit``) reports a violation. PASS: neither.
The verdict is one run of tier ``compare`` with cell ``compare:<batch>``. A plan with no job (nothing for the driver to run,
e.g. a batch the driver gives no harness part) is INFRA with the reason; nothing is queued.
"""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, cast

from . import REPO_ROOT

BATCHES = ("B1", "B2", "B4")
DRIVER = REPO_ROOT / "scripts" / "research" / "fullcmp_run.py"
MARGIN = (
    1.5  # the batch's rep 3 and end-of-batch rerun add jobs beyond the planned slots
)
SLACK_MIN = 60.0


class NoPlanError(ValueError):
    """The manifest plans no job for the batch: nothing to queue."""


def _module(name: str, path: Path):
    spec: Any = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_driver():
    """The driver module (scripts/research is not a package); it puts its own directory on sys.path."""
    return _module("fullcmp_run_compare", DRIVER)


def head_sha() -> str:
    r = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), capture_output=True, text=True
    )
    return r.stdout.strip() if r.returncode == 0 else ""


def driver_argv(batch: str, manifest: Path) -> list[str]:
    return [
        sys.executable,
        str(DRIVER),
        "--batch",
        batch,
        "--manifest",
        str(manifest),
        "--inline",
    ]


def job_budget(drv, batch: str, manifest: Path) -> tuple[float, float]:
    """(timeout, stall) minutes of the one job: the planned slots' own gpuq timeouts, plus room for rep 3 and the
    rerun, and the largest slot stall watch. Planning only: reads the manifest and the pin, runs nothing."""
    plan = drv.plan_batch(
        drv.load_rows(manifest), batch, json.loads(drv.PIN_PATH.read_text())
    )
    if not plan.jobs:
        raise NoPlanError(
            f"{batch}: the manifest plans no job (every row skipped or no {batch} rows)"
        )
    total = sum(j.timeout_min for j in plan.jobs)
    stall = max(j.stall_min for j in plan.jobs)
    return total * MARGIN + SLACK_MIN, stall


def expected_records(manifest_obj: dict, audit) -> list[tuple[str, str, int]]:
    """(engine, cell id, rep) of every record the audit expects: each manifest cell x its expected reps (the rep-3 rule)."""
    return [
        (cell["engine"], cell["cell"], rep)
        for cell in manifest_obj["cells"]
        for rep in range(audit.expected_reps(cell, manifest_obj))
    ]


def judge(
    batch: str,
    *,
    state: str,
    rc,
    log: str,
    expected: list[tuple[str, str, int]],
    complete,
    audit_rc,
) -> tuple[str, list[str]]:
    """The fail-closed verdict of one batch run (see the module docstring). ``complete(engine, cell, rep)`` says a
    raw record finished; ``audit_rc()`` runs the driver's audit and returns its exit status (called only when every
    record is present)."""
    if state != "done" or rc != 0:
        return "INFRA", [
            f"batch job state {state!r} rc {rc}: the driver did not finish cleanly"
        ]
    if not re.search(rf"^{re.escape(batch)}: \d+ jobs done, audit clean$", log, re.M):
        return "INFRA", [f"{batch}: no completion line in the job log"]
    if not expected:
        return "INFRA", [f"{batch}: the audit manifest expects no record"]
    missing = [f"{e}/{c} r{r}" for e, c, r in expected if not complete(e, c, r)]
    if missing:
        return "FAIL", [f"missing record: {m}" for m in missing[:20]] + [
            f"{len(missing)} missing in total"
        ]
    code = audit_rc()
    if code != 0:
        return "FAIL", [
            f"fullcmp_audit exit {code}: see the job log for the violations"
        ]
    return "PASS", [f"{len(expected)} records present, audit clean"]


def run(
    batch: str,
    *,
    manifest: Path | None = None,
    priority: int = 1,
    results: str | None = None,
    commit: str = "",
    gq=None,
    drv=None,
    log=print,
) -> tuple[str, list[str], list[str]]:
    """Queue, wait, judge and record one batch. Returns (status, reasons, job ids)."""
    from . import runner
    from .gpuq import Gpuq
    from .store import ResultStore

    if batch not in BATCHES:
        raise ValueError(f"unknown batch {batch!r} (have {BATCHES})")
    drv = drv or load_driver()
    import fullcmp_audit  # the driver's audit module (its directory is on sys.path after load_driver)

    manifest = Path(manifest or drv.fm.DEFAULT_OUT)
    gq = gq or Gpuq()
    commit = commit or head_sha()
    store = ResultStore(results)
    started = time.time()
    run_id = runner.new_run_id(commit, f"compare-{batch.lower()}")
    try:
        timeout, stall = job_budget(drv, batch, manifest)
    except NoPlanError as exc:  # nothing planned (the driver gave no harness part): nothing queued, INFRA
        return cast(
            "tuple[str, list[str], list[str]]",
            _record(
                store, run_id, batch, commit, started, "INFRA", [str(exc)], [], log
            ),
        )
    label = f"verify-compare-{batch.lower()}-{uuid.uuid4().hex[:6]}"  # not fullcmp-: the driver's foreign-job check ignores it
    jid = gq.submit(label, driver_argv(batch, manifest), timeout_min=timeout, stall_min=stall, mem_gb=24.0,
                    priority=priority, quiet=True, cwd=REPO_ROOT)  # fmt: skip
    log(
        f"compare {batch}: job {jid} ({timeout:.0f} min timeout, {stall:.0f} min stall)"
    )
    job = gq.wait(jid)
    text = gq.log_text(job.id)
    audit_manifest = drv.AUDIT_DIR / f"{batch}_audit_manifest.json"
    if job.state == "done" and job.rc == 0 and not audit_manifest.is_file():
        status, reasons = (
            "INFRA",
            [f"{batch}: the driver wrote no audit manifest at {audit_manifest}"],
        )
    else:
        obj = (
            json.loads(audit_manifest.read_text())
            if audit_manifest.is_file()
            else {"cells": []}
        )
        status, reasons = judge(
            batch,
            state=job.state,
            rc=job.rc,
            log=text,
            expected=expected_records(obj, fullcmp_audit),
            complete=drv.cell_complete,
            audit_rc=lambda: drv.run_audit(drv.RAW_ROOT, audit_manifest),
        )
    return cast(
        "tuple[str, list[str], list[str]]",
        _record(store, run_id, batch, commit, started, status, reasons, [jid], log),
    )


def _record(store, run_id, batch, commit, started, status, reasons, jobs, log):
    """Store the one cell and the run's verdict; returns (status, reasons, job ids)."""
    from . import runner

    wall = round(time.time() - started, 1)
    store.append(
        run_id,
        runner.run_event(
            run_id,
            "compare",
            "m5",
            started,
            commit_sha=commit,
            branch=f"compare:{batch}",
        ),
    )
    store.append(run_id, {"t": "cell", "run_id": run_id, "cell_id": f"compare:{batch}", "session_id": f"{run_id}/compare",
                          "model": f"fullcmp-{batch}", "variant": "compare", "status": status, "wall_s": wall,
                          "probes_json": {"jobs": jobs}, "reasons": reasons})  # fmt: skip
    store.append(run_id, runner.run_event(run_id, "compare", "m5", started, commit_sha=commit, branch=f"compare:{batch}",
                                          ended=time.time(), verdict=status, wall_s=wall))  # fmt: skip
    log(
        f"compare {batch}: {status} {'; '.join(reasons)[:300]}  job {', '.join(jobs) or '-'}  run {run_id}"
    )
    return status, reasons, jobs
