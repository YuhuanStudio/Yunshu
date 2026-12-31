#!/usr/bin/env python3
"""Batch driver for the full fair comparison (FULLCMP_SPEC.md, user 2026-11-03).

Reads manifest rows (manifest.jsonl, written by fullcmp_manifest.py) for one batch and turns them
into gpuq jobs. Only status "unverified" rows are runnable (costed, census gives no negative
evidence); "unsupported" and "cut" rows are skipped and listed. A row also needs a tfbench part
(see harness_part) or it is skipped and listed with the reason.

Grouping: one server configuration = (engine, model, thinking). Each group becomes one job per rep
when its estimate fits the planning limit (70% of the 20 min cap = 14 min, JOB_LIMIT_MIN, including
job_budget per job: gate, startup, cells, post, finalize, shutdown); a larger group is split into consecutive chunks that each fit. A cell is one
tfbench invocation with its own server start, so cells of a chunk run back to back in one job, each
cold-starting its server. A single cell above the 14 min limit gets a job of its own, flagged
over_margin (it still runs; above 20 min it is refused). Each job's gpuq --timeout is est x 1.3 (floor
1.3 x the itemized total, floored by the longest same-kind run, capped at 20 min); see job_budget.

Rotation (rep r): the batch's engines, in manifest order, are rotated left by r, so rep r starts at
engine (r mod n). Within a rep, a group's jobs for one engine are consecutive; engines follow the
rotated order. Across a rep boundary the last engine of rep r is engine (r-1 mod n) and the first
engine of rep r+1 is engine (r+1 mod n), so they differ whenever n >= 3 (n = 2 is unavoidable; the
dry run prints the count). The rep-3 slots use rotation by REP3_INDEX (2), the same rule as
fullcmp_reps.rep3_order.

Submission: one job per (engine, group, chunk, rep):
    gpuq submit --label fullcmp-<batch>-<engine>-<group>[-pK]-r<rep> --priority 1 --quiet -- <cmd>
where <cmd> is `/bin/sh -c "mkdir -p <dir> && <tfbench cell 1> && ..."`, one tfbench invocation per
cell with env TFB_FULLCMP=1, TFB_TELEMETRY_DIR, the pinned Yunshu tree (TFB_YUNSHU_BIN /
TFB_YUNSHU_SRC / PYTHONPATH from yunshu_pin.json) and an isolated HOME per engine. Raw output:
<RAW_ROOT>/<engine>/<cell>-r<rep>.jsonl.

Quiet machine: before a batch the driver runs fullcmp_quiet.gate on the host (refuses, exit 2,
naming the foreign holders); each job runs the same gate first, inside the job, with 3 retries 30 s
apart (fullcmp_quiet.py gate, log under <RUN_DIR>/quiet/<label>.jsonl). Every cell command carries
TFB_JOB_LABEL (the job's label) and GPUQ_DIR, so tfbench can resolve the job id when gpuq does not
export GPUQ_JOB_ID (fullcmp_provenance.resolve_job_id).

Phases: the swap-stability preflight (fullcmp_preflight.py) runs before submitting, as a CPU job
through gpuq. Then ONE blocking `gpuq wait` over all job ids, then fullcmp_audit.py over the raw
root, then fullcmp_reps.py lists cells needing rep 3; those are queued as a second, flagged
submission (label suffix -rep3) and waited for the same way.

Exit status: 0 ok; 1 failed job, audit violation, or failed rep-3 job; 2 refused (foreign GPU job,
preflight failed, unmapped row, bad input).

Usage:
    fullcmp_run.py --batch B1 --manifest MANIFEST.jsonl [--engines a,b] [--rep N]
                   [--dry-run] [--phase preflight|run] [--allow-foreign]
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import tomllib
import uuid
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import bench_engines  # noqa: E402
import fullcmp_checkout as fc  # noqa: E402
import fullcmp_manifest as fm  # noqa: E402
import fullcmp_provenance as fp  # noqa: E402
import fullcmp_quiet  # noqa: E402
from fullcmp_profile import profile_env  # noqa: E402

from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)

SCRIPTS = Path(__file__).resolve().parent
TFBENCH = SCRIPTS / "tfbench.py"
AUDIT = SCRIPTS / "fullcmp_audit.py"
REPS = SCRIPTS / "fullcmp_reps.py"
PREFLIGHT = SCRIPTS / "fullcmp_preflight.py"
QUIET = SCRIPTS / "fullcmp_quiet.py"
PROFILE_SCRIPT = SCRIPTS / "fullcmp_profile.py"

# Harness commands run with THIS checkout's venv (the worktree that holds the driver), never the
# main checkout's .venv. gpuq itself is invoked by its literal path (user rule).
REPO_ROOT = Path(__file__).resolve().parents[2]
MAIN_CHECKOUT = host.MAIN_CHECKOUT + "/"  # the shared checkout other agents commit in
HARNESS_PY = str(REPO_ROOT / ".venv" / "bin" / "python")
if (
    not Path(HARNESS_PY).exists()
):  # a worktree without its own venv (verify trees, extra worktrees): this interpreter
    HARNESS_PY = sys.executable
GPUQ = f"{host.MAIN_CHECKOUT}/scripts/dev/gpuq"
WRAP_ROOT = host.FULLCMP_ROOT / "wrap"
TFOUT_ROOT = host.FULLCMP_ROOT / "tfout"  # tfbench server homes and logs
GPUQ_DIR_DEFAULT = host.GPUQ_DIR_DEFAULT
# One prompt corpus for every batch: tfbench reads TFB_WORK/prompts/<kind>-<ctx>.txt in every cell.
TFB_WORK_DIR = str(host.BUILD_ROOT / "snapshot014-b2")

RUN_DIR = host.COMPETITORS / "compsync/fullcmp-1103"
PIN_PATH = RUN_DIR / "yunshu_pin.json"
THRESH_PATH = RUN_DIR / "rep_thresholds.json"
AUDIT_DIR = RUN_DIR / "audit"
PREFLIGHT_DIR = RUN_DIR / "preflight"
QUIET_DIR = RUN_DIR / "quiet"
RAW_ROOT = host.FULLCMP_ROOT / "raw"
# --wiring-only: a wiring check (does the engine start, does its engaged-mode line show) bypasses the quiet-machine gates. Every cell record carries
# wiring_only=true, the audit refuses such a cell and the results store never ingests it: it is no timing evidence, never a timed cell.
WIRING_ONLY = False
# --direction-only: a direction run (one rep, ranking evidence) on a host that does not pass the quiet gate. The gate still RUNS and
# RECORDS (holders with attribution, contended verdict) in the batch record and every cell header, nothing is refused for
# contention, and every cell carries direction_only=true: the audit refuses it and the results store never ingests it.
DIRECTION_ONLY = False
HOME_ROOT = host.FULLCMP_ROOT / "home"
MODEL_PATH = host.FLAGSHIP_MODEL

BATCH_ORDER = ("B1", "B2", "B4")
SMOKE_BATCH = (
    "SMOKE"  # pre-flight matrix (fullcmp_manifest --smoke); audits only its own rows
)
BATCH_CHOICES = BATCH_ORDER + (SMOKE_BATCH,)
JOB_CAP_MIN = 20.0  # gpuq job cap (default --timeout); a job above it is killed
SINGLE_CELL_CAP_MIN = 45.0  # a single unsplittable cell may run this long (its own 1.3 x budget as timeout)
JOB_MARGIN = (
    0.7  # planned chunks stay <= 70% of the cap (>= 30% margin for estimate error)
)
JOB_LIMIT_MIN = JOB_CAP_MIN * JOB_MARGIN  # 14 min: the chunk packing limit
JB = fm.TIMING["job_budget"]  # itemized per-job budget terms (fullcmp_cell_timing.json)
TIMEOUT_FACTOR = float(
    JB["margin_factor"]["value"]
)  # timeout = 1.3 x itemized total (>= 30% margin)
GATE_PRE_MIN = (
    float(JB["gate_retries"]["value"])
    * (float(JB["gate_wait_s"]["value"]) + float(JB["window_s"]["value"]))
    / 60.0
)  # quiet pre-gate, worst case: every attempt waits and checks
POST_MIN = float(JB["window_s"]["value"]) / 60.0  # one quiet_post snapshot per cell
FINALIZE_MIN = (
    float(JB["finalize_s"]["value"]) / 60.0
)  # telemetry/sampler/macmon stop per cell
SHUTDOWN_MIN = fm.OVERHEAD_S / 60.0  # memory idle + shutdown per cell (measured)
STALL_FLOOR_MIN = float(JB["stall_floor_min"]["value"])
SHORT_LANE_MIN = float(
    JB["short_lane_min"]["value"]
)  # gpuq: timeout <= this is the short lane
REP3_INDEX = 2  # same as fullcmp_reps.REP3_INDEX
# seconds between the cold reply and the follow-up of an idle cell (manifest: 5 s idle)
IDLE_THINK_S = fm.IDLE_S
CONC_TRIALS = (
    2  # conc records per cell per rep (tfbench --conc-trials); each holds conc requests
)
PRIORITY = "1"
# --inline (yunshu-verify compare): this process is ONE gpuq job and runs every planned job's own command here,
# one after another, instead of nesting `gpuq submit` (same argv, env and output files; see run_inline).
INLINE = False
RUN_ID = "fullcmp-1103"
ACTIVE_STATES = ("pending", "running", "paused")
JOB_ID_RE = re.compile(r"\d{4}-\d{6}-\d{2}-\S+")  # gpuq job id: <run>-<seq>-<label>
PREFLIGHT_TIMEOUT_MIN = "10"


# ---------------------------------------------------------------------------
# Manifest rows and planning
# ---------------------------------------------------------------------------


def load_rows(path) -> list[dict]:
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def rotate(order, rep: int) -> list:
    """Rotated interleave: rep r starts at order[r mod n]."""
    if not order:
        return []
    k = rep % len(order)
    return list(order[k:]) + list(order[:k])


def prompt_variant(row: dict) -> int:
    """0 = the real corpus prompt (every real-matrix row); N > 0 = a smoke-only variant file."""
    return int(row.get("prompt_variant") or 0)


def prompt_id(row: dict) -> str:
    """'<kind>-<ctx>' for variant 0 (unchanged for the real matrix), '<kind>-<ctx>-v<N>' otherwise."""
    base = f"{row['prompt_kind']}-{row['ctx_tokens']}"
    n = prompt_variant(row)
    return f"{base}-v{n}" if n else base


def harness_part(row: dict):
    """(tfbench part, extra args, None) for a row tfbench can run, else (None, None, reason).
    A variant row adds --prompt-variant N; variant 0 adds nothing, so real command lines are unchanged."""
    part, extra, reason = _base_harness_part(row)
    n = prompt_variant(row)
    if part is not None and n:
        extra = [*extra, "--prompt-variant", str(n)]
    if part is not None and row.get("batch") == SMOKE_BATCH:
        # the smoke's usage-shape evidence: the first raw usage chunk lands in the session header
        extra = [*(extra or []), "--log-usage-sample"]
    return part, extra, reason


def _base_harness_part(row: dict):
    if row.get("table") == "agent":
        return None, None, "agent task selection not in tfbench CLI"
    if row.get("table") == "behaviour":
        return None, None, "behaviour checks not in tfbench CLI"
    sampling = row.get("sampling") or "greedy"
    if sampling not in ("greedy", "genconfig"):
        return None, None, f"sampling {sampling} not in tfbench CLI"
    if sampling == "genconfig" and int(row["conc"]) != 1:
        return None, None, "genconfig sampling is a conc-1 decode cell only"
    if (
        row.get("turns") == "idle5"
        and "fu_idle" in (row.get("phases") or ())
        and row.get("prompt_kind") in ("code", "prose")
        and int(row["conc"]) == 1
    ):
        # idle follow-up: the cold reply, then the follow-up after the idle gap (tfbench --think-s)
        return (
            "decode",
            [
                "--only-ctx",
                str(row["ctx_tokens"]),
                "--only-kind",
                row["prompt_kind"],
                "--decode-tokens",
                str(row["out_len"]),
                "--phases",
                "cold,turn2",
                "--think-s",
                str(IDLE_THINK_S),
            ],
            None,
        )
    kind = row.get("prompt_kind")
    conc = int(row["conc"])
    if row.get("turns") == "restart":
        # cold prefill, then the same prompt on a relaunched server that reads the same HOME
        # (tfbench restart_server): the disk prefix tier is the only way that row can hit
        if conc != 1 or kind not in ("code", "prose"):
            return None, None, "restart cell is a conc-1 code/prose decode cell"
        return (
            "decode",
            [
                "--only-ctx",
                str(row["ctx_tokens"]),
                "--only-kind",
                kind,
                "--decode-tokens",
                str(row["out_len"]),
                "--phases",
                "cold,restart",
            ],
            None,
        )
    if row.get("turns") == "mixed":
        # one long request and short ones started together (tfbench part_mixed); the short
        # requests are the conc row's n - 1
        return (
            "mixed",
            [
                "--mixed-long-ctx",
                str(row["ctx_tokens"]),
                "--mixed-short-n",
                str(conc - 1),
                "--mixed-short-ctx",
                "1024",
                "--conc-tokens",
                str(row["out_len"]),
                "--conc-trials",
                str(CONC_TRIALS),
                *concurrency_args(row),
            ],
            None,
        )
    if row.get("turns") not in (None, "single"):
        return None, None, f"turns={row.get('turns')} not in tfbench CLI"
    if kind not in ("code", "prose", *fm.FAMILY_KINDS):
        return None, None, f"prompt kind {kind} not in tfbench CLI"
    if conc == 1:
        args = [
            "--only-ctx",
            str(row["ctx_tokens"]),
            "--only-kind",
            kind,
            "--decode-tokens",
            str(row["out_len"]),
        ]
        # thinking / image flags only where they differ from the defaults: plain decode command
        # lines stay exactly as before
        if row.get("thinking") not in (None, "off"):
            args += ["--thinking", str(row["thinking"])]
        if row.get("media") not in (None, "none"):
            args += ["--media", str(row["media"])]
        if sampling == "genconfig":
            args += ["--sampling", "genconfig"]
        # tfbench runs every decode phase unless told otherwise: pass exactly the manifest's
        # phases (lead 2026-11-03: the audit expects the manifest phases, so the run must match)
        planned = set(row.get("phases") or ())
        if planned and planned <= {"cold", "warm", "turn2"}:
            args += [
                "--phases",
                ",".join(p for p in ("cold", "warm", "turn2") if p in planned),
            ]
        return ("decode", args, None)
    # both names: the real matrix's conc-same sweep and the --smoke-conc same-prompt sweep
    same = (
        []
        if row.get("sweep") not in ("conc-same", "smoke-conc-same")
        else ["--conc-same"]
    )
    return (
        "conc",
        [
            "--conc-ns",
            str(conc),
            "--conc-ctx",
            str(row["ctx_tokens"]),
            "--conc-tokens",
            str(row["out_len"]),
            "--conc-trials",
            str(CONC_TRIALS),
            *same,
            *concurrency_args(row),
        ],
        None,
    )


# Engines whose context option is per stream / per slot / per conversation (TensorFold --context, Kapitsa --context,
# mlx-serve --ctx-size, llama.cpp -c / -np): a concurrent cell is launched with a context sized to the cell
# (longest request + output + margin), not the 140000 of a decode cell. The other engines keep their context.
CONC_CTX_ENGINES = (
    "tf-1.2.1",
    "tf-1.1.8",
    "mlx-serve-26.11.1",
    "kapitsa-0.2.26",
    "kapitsa-0.2.31",
    "llama-cpp-b12061",
    "tf-1.3.4",
    "llama-cpp-b12651",
)
CTX_MARGIN = 1024  # template, system text and the warm-up requests


def cell_context(row: dict) -> int:
    """Tokens one request of a concurrent cell needs: the longest prompt (conc ctx, or the mixed long request) +
    output + margin, rounded up to 1024."""
    need = int(row["ctx_tokens"]) + int(row["out_len"]) + CTX_MARGIN
    return -(-need // 1024) * 1024


def concurrency_args(row: dict) -> list[str]:
    """Launch configuration of a concurrent cell, as tfbench args: --parallel N (every engine reads it where it has
    such a flag) and, for the engines with a per-stream context, --ctx-tokens sized to the cell."""
    args = ["--parallel", str(int(row["conc"]))]
    if row["engine"] in CONC_CTX_ENGINES:
        args += ["--ctx-tokens", str(cell_context(row))]
    return args


def row_reps(row: dict) -> int:
    return int(row.get("reps") or 1)


def cell_est(row: dict) -> float:
    """Estimated GPU minutes for ONE rep of the row (the manifest est includes all reps)."""
    return float(row["est_gpu_min"]) / row_reps(row)


def group_key(row: dict) -> tuple:
    return (row["engine"], row["model"], row.get("thinking") or "off")


def group_slug(row: dict) -> str:
    return f"{row['model']}-th-{row.get('thinking') or 'off'}"


def startup_s(engine: str) -> float:
    """Model-load and ready budget of one server start, seconds: max(1.5 x the longest ready_s seen on
    disk, the engine default). The default is a floor: a header on disk can be too early (a killed
    job never writes one)."""
    defaults = JB["startup_default_s"]["value"]
    floor = float(defaults.get(engine, defaults["default"]))
    seen = JB["startup_seen_s"].get(engine)
    if seen:
        return max(float(JB["startup_factor"]["value"]) * float(seen["value"]), floor)
    return floor


# Engines whose mixed (one long + short concurrent) cell can run silent for minutes: a stall limit of
# MIXED_SLOW_STALL_MIN applies to their mixed jobs even with heartbeats (defense in depth).
MIXED_SLOW_ENGINES = ("mlx-vlm-server", "splash-1.5.0", "splash-1.7.1", "tf-1.1.8")
MIXED_SLOW_STALL_MIN = 10.0
MIXED_PROBE_MIN = (
    float(JB["mixed_probe_s"]["value"]) / 60.0
)  # the concurrent probe of a mixed cell


def is_slow_mixed(row: dict) -> bool:
    return row.get("turns") == "mixed" and row.get("engine") in MIXED_SLOW_ENGINES


def mixed_work_min(row: dict) -> float:
    """Minutes of one mixed cell, one rep: CONC_TRIALS trials, each one long request's prefill, the
    short requests' prefills (summed: conservative), and the concurrent decode (out tokens at the
    measured or assumed concurrency slowdown). Excludes boot, idle, shutdown and probe."""
    eng, conc = row["engine"], int(row["conc"])
    ctx, out = int(row["ctx_tokens"]), int(row["out_len"])
    per_trial = (
        ctx / fm.prefill_tps(eng, ctx)
        + (conc - 1) * 1024 / fm.prefill_tps(eng, 1024)
        + out * fm.slowdown(eng, ctx, conc) / fm.decode_tps(eng, ctx)
    )
    return CONC_TRIALS * per_trial / 60.0


def cell_budget(row: dict) -> dict:
    """Itemized minutes of one cell for one rep: its own server start, the modelled work, the memory
    idle and shutdown, the quiet_post snapshot and the finalize. A mixed cell's work is its own model
    (mixed_work_min); other cells use the manifest estimate minus the manifest's own boot and idle."""
    ready = fm.ENGINE_PERF[row["engine"]]["ready_s"]
    if row.get("turns") == "mixed":
        work = mixed_work_min(row)
        if row["engine"] in MIXED_SLOW_ENGINES:
            work += MIXED_PROBE_MIN  # the probe repeats the N concurrent requests
    else:
        work = max(0.0, cell_est(row) - (ready + fm.OVERHEAD_S) / 60.0)
    return {
        "startup": startup_s(row["engine"]) / 60.0,
        "cells": work,
        "shutdown": SHUTDOWN_MIN,
        "post": POST_MIN,
        "finalize": FINALIZE_MIN,
    }


def job_budget(rows: list[dict], prior_min: float = 0.0) -> dict:
    """One job's itemized budget (minutes, one rep). total = gate_pre + every cell's terms.
    timeout = 1.3 x total, never below 1.3 x prior_min (the longest same-kind run), capped at the
    20 min cap. stall = silence limit: >= 5 min, >= 2 x startup, >= 2 x the gate windows. lane is
    the short lane only when gpuq would classify the timeout as short (<= 10 min), which by
    construction means total with the 30% margin is under 10 min."""
    parts = [cell_budget(r) for r in rows]
    out = {
        k: sum(p[k] for p in parts)
        for k in ("startup", "cells", "shutdown", "post", "finalize")
    }
    out["gate_pre"] = GATE_PRE_MIN
    out["total"] = GATE_PRE_MIN + sum(
        out[k] for k in ("startup", "cells", "shutdown", "post", "finalize")
    )
    want = TIMEOUT_FACTOR * max(out["total"], prior_min)
    # one cell that cannot be split (a mixed 128K c8 cell on a slow-prefill engine) may exceed the 20 min cap:
    # its timeout is its own 1.3 x budget, up to SINGLE_CELL_CAP_MIN; a multi-cell job stays at the cap
    cap = SINGLE_CELL_CAP_MIN if len(rows) == 1 else JOB_CAP_MIN
    out["timeout"] = min(cap, math.ceil(round(want * 10, 6)) / 10)  # 0.1 min steps
    out["stall"] = max(
        STALL_FLOOR_MIN,
        2.0 * startup_s(rows[0]["engine"]) / 60.0,
        2.0 * GATE_PRE_MIN,
    )
    if (
        any(r.get("turns") == "mixed" for r in rows)
        and rows[0]["engine"] in MIXED_SLOW_ENGINES
    ):
        out["stall"] = max(out["stall"], MIXED_SLOW_STALL_MIN)
    out["lane"] = "short" if out["timeout"] <= SHORT_LANE_MIN else "normal"
    out["n_cells"] = len(rows)
    return out


def pack_chunks(rows: list[dict], cap: float = JOB_LIMIT_MIN) -> list[list[dict]]:
    """Consecutive chunks (in id order) whose job_budget total is <= cap, the 70% planning limit by
    default. Cells of one group share a job, not a server: each cell is its own tfbench invocation
    with its own server start (budgeted per cell). A single row above the limit gets its own chunk
    (the caller reports it: over_margin)."""
    chunks: list[list[dict]] = []
    cur: list[dict] = []
    for row in sorted(rows, key=lambda r: r["id"]):
        if is_slow_mixed(row):
            # a slow engine's mixed cell (probe budget included) runs alone: v0 and v1 never share a job
            if cur:
                chunks.append(cur)
                cur = []
            chunks.append([row])
            continue
        if cur and job_budget(cur + [row])["total"] > cap:
            chunks.append(cur)
            cur = []
        cur.append(row)
    if cur:
        chunks.append(cur)
    return chunks


def prior_wall_min(batch: str, engine: str) -> float:
    """Longest measured wall of an earlier job of the same batch and engine (fm.TIMING history)."""
    return max(
        (
            float(h["wall_min"]["value"])
            for h in fm.TIMING["job"]["history"]
            if h["batch"] == batch and h["engine"] == engine
        ),
        default=0.0,
    )


@dataclass
class Job:
    label: str
    batch: str
    engine: str
    group: str
    rep: int
    cells: list[dict]
    est_min: float
    cmd: list[str]  # argv after `gpuq submit ... --`
    over_cap: bool = False  # est above the 20 min cap: refused
    over_margin: bool = (
        False  # est above the 70% planning limit: a single cell, run alone
    )
    timeout_min: float = JOB_CAP_MIN
    stall_min: float = STALL_FLOOR_MIN
    lane: str = "normal"
    budget: dict = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    script: str = ""  # job body, written to cmd[1] by write_wrapper before submit

    @property
    def cell_ids(self) -> list[str]:
        return [c["id"] for c in self.cells]

    def submit_argv(self) -> list[str]:
        return [
            GPUQ,
            "submit",
            "--label",
            self.label,
            "--timeout",
            f"{self.timeout_min:g}",
            "--stall",
            f"{self.stall_min:g}",
            "--priority",
            PRIORITY,
            "--quiet",
            "--",
            *self.cmd,
        ]


OWN_PIN_ENGINES = ("yunshu-pb2", "yunshu-next")
ACTIVE_CHECKOUTS = None
ACTIVE_PINS = {}


@contextlib.contextmanager
def checkout_run(pin, output):
    """Own every tree used during one invocation."""
    global ACTIVE_CHECKOUTS, ACTIVE_PINS
    with fc.Checkouts(REPO_ROOT, output) as checkouts:
        previous = ACTIVE_CHECKOUTS, ACTIVE_PINS
        ACTIVE_CHECKOUTS, ACTIVE_PINS = checkouts, {}
        try:
            bound = checkout_pin(pin)
            ACTIVE_PINS["yunshu"] = bound
            yield bound
        finally:
            ACTIVE_CHECKOUTS, ACTIVE_PINS = previous


def checkout_pin(pin):
    """Bind a pin to this run’s checkout, preserving its interpreter and metadata."""
    result = dict(pin)
    tree = ACTIVE_CHECKOUTS.checkout(pin["sha"])
    result["sha"] = fc.resolve_commit(REPO_ROOT, pin["sha"])
    result["worktree"] = str(tree)
    result["launch"] = dict(pin["launch"])
    env = dict(result["launch"]["harness_env"])
    env["TFB_YUNSHU_SRC"] = env["PYTHONPATH"] = str(tree / "python")
    result["launch"]["harness_env"] = env
    path = ACTIVE_CHECKOUTS.root / (
        result["sha"] + "-" + str(len(ACTIVE_PINS)) + ".json"
    )
    path.write_text(json.dumps(result))
    result["_pin_path"] = str(path)
    return result


def yunshu_pins() -> dict:
    """Per-Yunshu-engine tree sha and python for the audit manifest (dev0 keeps the top-level section)."""
    out = {}
    for eng in OWN_PIN_ENGINES:
        p = engine_pin(eng, {})
        out[eng] = {"git_sha": p["sha"], "python": p["python_executable"]}
    return out


def engine_pin(engine: str, pin: dict) -> dict:
    """The pin whose tree a cell of this engine runs from: the Phase B preview has its own pin
    (fullcmp_provenance.pin_path_for); every other engine keeps the given pin (dev0 for Yunshu)."""
    if engine not in OWN_PIN_ENGINES:
        return pin
    if ACTIVE_CHECKOUTS is None:
        return json.loads(fp.pin_path_for(engine).read_text())
    if engine not in ACTIVE_PINS:
        ACTIVE_PINS[engine] = checkout_pin(
            json.loads(fp.pin_path_for(engine).read_text())
        )
    return ACTIVE_PINS[engine]


def cell_env(
    engine: str,
    pin: dict,
    label: str = "",
    telemetry_root=None,
    extra=(),
    group: str = "",
    profile: bool = False,
) -> list[str]:
    """Env assignments every harness command carries (pinned Yunshu tree, isolated HOME).
    Observe is decided here, never left to tfbench's default: a timed cell exports TFB_OBSERVE=0
    (YUNSHU_OBSERVE off); only a profile cell exports TFB_OBSERVE=1 with TFB_PROFILE=1.
    TFB_TELEMETRY_DIR is the raw root: tfbench writes <root>/<engine>/<cell>-rN.telemetry.jsonl,
    the same place the audit reads it beside each cell file. GPUQ_JOB_ID is not set here: gpuq
    exports it to the current daemon's jobs only. TFB_JOB_LABEL (the label this job was
    submitted under) plus GPUQ_DIR let tfbench resolve the job id when it is missing."""
    selected_pin = engine_pin(engine, pin)
    harness = selected_pin["launch"]["harness_env"]
    env = [
        "TFB_FULLCMP=1",
        *(
            [f"TFB_YUNSHU_PIN={selected_pin['_pin_path']}"]
            if "_pin_path" in selected_pin
            else []
        ),
        f"TFB_TELEMETRY_DIR={telemetry_root or RAW_ROOT}",
        f"TFB_YUNSHU_BIN={harness['TFB_YUNSHU_BIN']}",
        f"TFB_YUNSHU_SRC={harness['TFB_YUNSHU_SRC']}",
        f"PYTHONPATH={harness['PYTHONPATH']}",
        f"HOME={HOME_ROOT / engine / label if label else HOME_ROOT / engine}",
        f"GPUQ_DIR={GPUQ_DIR_DEFAULT}",
        f"TFB_WORK={TFB_WORK_DIR}",
        f"TFB_MLXLM_PY={pin['python_executable']}",
        f"TFB_OUT={TFOUT_ROOT}",
        f"TFB_OBSERVE={'1' if profile else '0'}",
        f"TFB_HARNESS_COMMIT={HARNESS_COMMIT}",
        *(["TFB_WIRING_ONLY=1"] if WIRING_ONLY else []),
        *(["TFB_DIRECTION_ONLY=1"] if DIRECTION_ONLY else []),
        f"TFB_HARNESS_TREE={HARNESS_TREE}",
    ]
    if profile:
        env.append("TFB_PROFILE=1")
    if label:
        env.append(f"TFB_JOB_LABEL={label}")
    # tfbench fails closed without these (fullcmp_provenance.REQUIRED_ENV); the group is the
    # manifest cell group, which the audit matches against each header.
    env.append(f"TFB_RUN_ID={RUN_ID}")
    if group:
        env.append(f"TFB_GROUP={group}")
    return env + list(extra)


PROMPT_VARIANT_DIR = host.FULLCMP_ROOT / "smoke-prompts"  # smoke variants (N > 0)
PROMPT_SHA_TABLE = host.COMPETITORS / "compsync/fullcmp-1103/prompt_files.sha256.txt"


def _sha_table(path: Path = PROMPT_SHA_TABLE) -> dict[str, str]:
    """name -> sha256 from the prompt table ('<sha>  <name>' lines, sha256sum format)."""
    table: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.strip():
                sha, name = line.split(maxsplit=1)
                table[name.strip()] = sha
    return table


def prompt_corpus_problems(
    rows: list[dict],
    work_dir: str = TFB_WORK_DIR,
    variant_dir: Path = PROMPT_VARIANT_DIR,
    sha_table: dict[str, str] | None = None,
) -> list[str]:
    """Fail closed before any job is written. Every (kind, ctx, variant) the given cells read must have
    its prompt file (variant 0: the TFB_WORK corpus; variant N: the smoke variant dir) and a sha256 row in
    the prompt table that matches the file. Family kinds read the prose file, as tfbench does.
    Each problem names the (kind, ctx, variant). An empty list means every cell's prompt is present."""
    prompts = Path(work_dir) / "prompts"
    if not prompts.is_dir():
        return [f"TFB_WORK prompt dir missing: {prompts}"]
    table = _sha_table() if sha_table is None else sha_table
    need: dict[str, tuple[str, int, int]] = {}
    for r in rows:
        if "ctx_tokens" not in r or not r.get("prompt_kind"):
            continue  # behaviour / agent rows carry no decode prompt
        base = "prose" if r["prompt_kind"] in fm.FAMILY_KINDS else r["prompt_kind"]
        n = prompt_variant(r)
        name = f"{base}-{int(r['ctx_tokens'])}" + (f"-v{n}" if n else "") + ".txt"
        need.setdefault(name, (base, int(r["ctx_tokens"]), n))
    problems = []
    for name in sorted(need):
        kind, ctx, n = need[name]
        where = "" if not n else f" (kind={kind} ctx={ctx} variant={n})"
        path = (prompts if n == 0 else variant_dir) / name
        if not path.is_file():
            problems.append(f"missing prompt file {path}{where}")
            continue
        if name not in table:
            problems.append(f"no sha256 row for {name} in {PROMPT_SHA_TABLE}{where}")
            continue
        import hashlib  # noqa: PLC0415

        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != table[name]:
            problems.append(
                f"sha256 mismatch for {path}: table {table[name]} file {got}{where}"
            )
    return problems


def record_refusal(batch: str, kind: str, problems: list[str]) -> None:
    """A submit-time refusal leaves a trace next to stderr (RUN_DIR/refusals.jsonl), so its live use can be read later, not only seen in a terminal."""
    try:
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        with (RUN_DIR / "refusals.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    {
                        "t": time.time(),
                        "batch": batch,
                        "kind": kind,
                        "problems": problems,
                    }
                )
                + "\n"
            )
    except OSError:
        pass  # the refusal itself (exit 2 + stderr) is the gate; the trace is best effort


def evidence_problems(jobs: list[Job], table) -> list[str]:
    """Before any model load: every engine's expected spec mode needs an evidence-table entry (else the cell's engagement
    check can only fail at the END of the run: 'engaged None' / 'no per-request acceptance item'). AR modes and
    probe-only engines carry no table entry."""
    import fullcmp_engaged as fe

    problems = []
    for engine in dict.fromkeys(j.engine for j in jobs):
        mode = _expected_spec_mode(engine)
        if (
            mode is None
            or mode in fe.AR_MODES
            or fe.manifest_key(engine) in fe.PROBE_ONLY_ENGINES
        ):
            continue
        if fe.mode_entry(table, engine, mode) is None:
            problems.append(
                f"{engine}: no evidence-table entry for expected mode {mode!r} (the engagement check would fail after the run)"
            )
    return problems


def output_problems(jobs: list[Job]) -> list[str]:
    """Before any model load: a cell writes a fresh file (tfbench refuses an existing one), so a leftover raw file for a
    planned engine x cell x rep fails that job; profile rows are rewritten, not checked."""
    out = []
    for j in jobs:
        if "-prof" in j.label:
            continue
        for c in j.cells:
            p = raw_path(j.engine, c["id"], j.rep)
            if p.exists():
                out.append(f"{p} exists; a fullcmp cell writes a fresh file")
    return out


def raw_path(engine: str, cell_id: str, rep: int) -> Path:
    return RAW_ROOT / engine / f"{cell_id}-r{rep}.jsonl"


def profile_path(engine: str, cell_id: str) -> Path:
    """Layer-2 profile rows: outside <engine>/<cell>-rN.jsonl, so the audit never reads them."""
    return RAW_ROOT / "profile" / engine / f"{cell_id}-prof.jsonl"


LOG_USAGE_SAMPLE = (
    False  # --log-usage-sample: tfbench keeps the first raw usage chunk (smokes)
)


def cell_command(
    row: dict, rep: int, pin: dict, label: str = "", profile: bool = False
) -> list[str] | None:
    part, extra, reason = harness_part(row)
    if part is None:
        return None
    if profile:
        out = profile_path(row["engine"], row["id"])
        env = cell_env(
            row["engine"],
            pin,
            label,
            telemetry_root=RAW_ROOT / "profile",
            extra=profile_env(row["engine"]),
            group=comparison_group(row),
            profile=True,
        )
        rep = 0
    else:
        out = raw_path(row["engine"], row["id"], rep)
        env = cell_env(
            row["engine"], pin, label, group=comparison_group(row), profile=False
        )
    return [
        "env",
        *env,
        HARNESS_PY,
        str(TFBENCH),
        "--engine",
        bench_engines.tfbench_engine(row["engine"]),
        "--part",
        part,
        "--rep",
        str(rep),
        "--out",
        str(out),
        "--model",
        MODEL_PATH,
        # no fullcmp gate reads idle_* (reps and power read the peak): skip the 30 s idle wait per cell
        "--idle-s",
        "0",
        *extra,
        *(["--log-usage-sample"] if LOG_USAGE_SAMPLE and not profile else []),
    ]


def quiet_gate_argv(label: str) -> list[str]:
    """Quiet-machine gate run first inside the job: up to 3 retries 30 s apart, then the job
    fails naming the holders (fullcmp_quiet.gate). Its attempts are logged per job label."""
    return [
        HARNESS_PY,
        str(QUIET),
        "gate",
        *(["--record-only"] if DIRECTION_ONLY else []),
        "--log",
        str(QUIET_DIR / f"{label}.jsonl"),
    ]


def job_cleanup_trap(label: str, engines=()) -> str:
    """Remove the job's HOMEs on every way out of the wrapper (normal end, a failed step under set -e,
    gpuq's SIGINT on timeout or stall, SIGTERM, SIGHUP): the engine disk caches in them filled the result
    disk when only tfbench's own cleanup ran (2026-11-08). The restart cell keeps its HOME between its two
    servers inside one tfbench run, which is all inside the wrapper. A retry has its own label, so its
    own fresh directories."""
    if not label:
        return ""
    paths = [TFOUT_ROOT / "home" / label]
    paths += [HOME_ROOT / e / label for e in sorted(set(engines))]
    dirs = " ".join(shlex.quote(str(d)) for d in paths)
    return (
        f"cleanup_homes() {{ rm -rf {dirs}; }}\n"
        "trap cleanup_homes EXIT\n"
        "trap 'exit 143' INT TERM HUP\n"
    )


def job_script(
    cells: list[dict], rep: int, pin: dict, label: str = "", profile: bool = False
) -> str:
    """Shell body of one gpuq job: quiet gate, then mkdir, then one tfbench invocation per cell
    (&&-chained, so a busy machine or a failed cell stops the rest of the job). A profile job
    appends the layer-2 row (fullcmp_profile.py) after each cell. The body is written to a
    wrapper file (write_wrapper) and gpuq runs `/bin/sh <wrapper>`: gpuq preflight treats every
    absolute argv element as an input path that must exist, so the gate never goes on the argv."""
    if profile:
        dirs = sorted({str(profile_path(c["engine"], c["id"]).parent) for c in cells})
    else:
        dirs = sorted({str(raw_path(c["engine"], c["id"], rep).parent) for c in cells})
    steps = [] if WIRING_ONLY else [shlex.join(quiet_gate_argv(label or "unlabelled"))]
    steps.append("mkdir -p " + " ".join(shlex.quote(d) for d in dirs))
    for c in cells:
        steps.append(shlex.join(cell_command(c, rep, pin, label, profile=profile)))
        if profile:
            out = profile_path(c["engine"], c["id"])
            steps.append(
                shlex.join(
                    [
                        HARNESS_PY,
                        str(PROFILE_SCRIPT),
                        "--cell",
                        str(out),
                        "--engine",
                        c["engine"],
                    ]
                )
            )
    trap = job_cleanup_trap(label, [c["engine"] for c in cells])
    return "set -e\n" + trap + " && ".join(steps) + "\n"


def wrapper_path(label: str) -> Path:
    return WRAP_ROOT / f"{label or 'unlabelled'}.sh"


def job_command(
    cells: list[dict], rep: int, pin: dict, label: str = "", profile: bool = False
) -> list[str]:
    """The argv a job runs: /bin/sh on its wrapper file (the body is job_script)."""
    return ["/bin/sh", str(wrapper_path(label))]


def write_wrapper(job: Job) -> Path:
    path = Path(job.cmd[1])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + job.script)
    path.chmod(0o755)
    return path


def _output_roots() -> tuple[str, ...]:
    return tuple(
        str(p)
        for p in (
            RAW_ROOT,
            HOME_ROOT,
            WRAP_ROOT,
            QUIET_DIR,
            PREFLIGHT_DIR,
            AUDIT_DIR,
            TFOUT_ROOT,
        )
    )


def script_problems(script: str) -> list[str]:
    """What gpuq preflight cannot see inside a job body: absolute inputs (the tfbench and gate
    scripts, the interpreter, --model, the pinned Yunshu tree) must exist, and no input may
    point into the main checkout. Output and home paths are created by the job, not checked."""
    problems: list[str] = []
    outs = _output_roots()
    # The driver's own checkout (REPO_ROOT) is the harness it runs: a path inside it is not a main-checkout
    # reference. When the driver runs from the main checkout itself (the e2e chains do), REPO_ROOT is the
    # main checkout and its own paths are exempt; any other main-checkout path is still refused.
    own = str(REPO_ROOT) + "/"

    def main_ref(value: str) -> bool:
        return (
            "/Yunshu/.venv" in value or value.startswith(MAIN_CHECKOUT)
        ) and not value.startswith(own)

    for tok in shlex.split(script):
        for part in (
            tok.split(":") if tok.startswith(("PYTHONPATH=", "TFB_")) else [tok]
        ):
            value = part.partition("=")[2] if re.match(r"^[A-Z_]+=", part) else part
            if not value.startswith("/") or "{" in value or value.startswith(outs):
                continue
            if main_ref(value):
                problems.append(f"job references the main checkout: {value}")
            elif not os.path.exists(value):
                problems.append(f"input path does not exist: {value}")
    body = script.replace(own, "")
    if "/Yunshu/.venv" in body or MAIN_CHECKOUT in body:
        problems.append("job body references the main checkout")
    return sorted(set(problems))


@dataclass
class Plan:
    batch: str
    runnable: list[dict]
    skipped: list[tuple[dict, str]]
    engine_order: list[str]
    jobs: list[Job]


def plan_jobs(
    rows_by_rep: dict[int, list[dict]],
    engine_order: list[str],
    pin: dict,
    batch: str,
    label_suffix: str = "",
    profile: bool = False,
) -> list[Job]:
    """Jobs for each rep in rows_by_rep (dict insertion order is the rep order). A profile plan
    takes one rep key (0) and labels each job ...-<part>-prof."""
    jobs: list[Job] = []
    for rep, rows in rows_by_rep.items():
        order = rotate(engine_order, rep)
        for engine in order:
            eng_rows = [r for r in rows if r["engine"] == engine]
            groups: dict[str, list[dict]] = {}
            for r in eng_rows:
                groups.setdefault(group_slug(r), []).append(r)
            for slug in sorted(groups):
                chunks = pack_chunks(groups[slug])
                for k, chunk in enumerate(chunks):
                    part_tag = f"-p{k + 1}" if len(chunks) > 1 else ""
                    budget = job_budget(chunk, prior_wall_min(batch, engine))
                    est = budget["total"]
                    # refused only when it cannot run: a multi-cell chunk above the cap (pack_chunks should
                    # have split it) or a single cell whose 1.3 x budget exceeds SINGLE_CELL_CAP_MIN
                    over = (est > JOB_CAP_MIN + 1e-9 and len(chunk) > 1) or (
                        TIMEOUT_FACTOR * est > SINGLE_CELL_CAP_MIN + 1e-9
                    )
                    margin = est > JOB_LIMIT_MIN + 1e-9
                    if profile:
                        label = f"fullcmp-{batch}-{engine}-{slug}{part_tag}-prof"
                        flags = ["profile"]
                    else:
                        label = f"fullcmp-{batch}-{engine}-{slug}{part_tag}-r{rep}{label_suffix}"
                        flags = ["rep3"] if label_suffix else []
                    jobs.append(
                        Job(
                            label=label,
                            batch=batch,
                            engine=engine,
                            group=slug,
                            rep=rep,
                            cells=chunk,
                            est_min=est,
                            cmd=job_command(chunk, rep, pin, label, profile=profile),
                            script=job_script(chunk, rep, pin, label, profile=profile),
                            over_cap=over,
                            over_margin=margin,
                            timeout_min=budget["timeout"],
                            stall_min=budget["stall"],
                            lane=budget["lane"],
                            budget=budget,
                            flags=flags,
                        )
                    )
    return jobs


def audited_batches(batch: str) -> list[str]:
    """Batches the audit covers for a run: a SMOKE run audits only its own rows; a real batch
    audits itself and every earlier batch in BATCH_ORDER."""
    if batch == SMOKE_BATCH:
        return [SMOKE_BATCH]
    return list(BATCH_ORDER[: BATCH_ORDER.index(batch) + 1])


def unknown_engines(rows: list[dict], batch: str, engines) -> list[str]:
    """Requested engine ids that have no manifest row in the batch."""
    known = {r.get("engine") for r in rows if r.get("batch") == batch}
    return [e for e in engines if e not in known]


_GPUQ_SHORT_LABEL = re.compile(r"(^|[-_])(tiny|smoke|dry)([-_]|$)", re.I)


def one_lane(jobs: list[Job]) -> list[Job]:
    """One gpuq lane for every job of a batch. gpuq picks a pending job by priority, then SHORT
    jobs first (timeout <= 10 min), then owner round-robin, then submission order (gpuq.py _pick),
    and it runs short jobs between long ones (_interleave_choice). A batch that mixes lanes is
    therefore reordered (2026-11-03 wire-1106: gpu_exclusive_rotation). If any job is normal, every
    job is normal: its timeout is raised above the 10 min short limit, so gpuq keeps submission
    order (one owner, one priority, same lane = FIFO). Fails loudly if the lanes still differ."""
    if any(j.lane == "normal" for j in jobs):
        for j in jobs:
            j.lane = "normal"
            j.timeout_min = max(j.timeout_min, SHORT_LANE_MIN + 0.5)
    lanes = {j.lane for j in jobs}
    if len(lanes) > 1:
        raise ValueError(
            f"batch mixes gpuq lanes {sorted(lanes)}: submission order would not hold"
        )
    # gpuq also treats a label with a tiny/smoke/dry word as short (gpuq.py _SHORT, _is_short)
    label_short = {bool(_GPUQ_SHORT_LABEL.search(j.label)) for j in jobs}
    if len(label_short) > 1:
        raise ValueError(
            "batch mixes short-named and normal-named labels: gpuq would reorder it"
        )
    return jobs


def plan_batch(
    rows: list[dict],
    batch: str,
    pin: dict,
    engines=None,
    rep=None,
    profile_rep: bool = False,
    profile_engines=None,
    profile_only: bool = False,
) -> Plan:
    batch_rows = [r for r in rows if r.get("batch") == batch]
    runnable, skipped = [], []
    for r in batch_rows:
        if r.get("status") != "unverified":
            skipped.append((r, f"status {r.get('status')}: {r.get('reason')}"))
            continue
        stub = bench_engines.stub_reason(r["engine"])
        if stub is not None:
            # a harness stub (lmstudio: no isolated-HOME start yet): listed as skipped, never planned
            skipped.append((r, stub))
            continue
        part, _extra, reason = harness_part(r)
        if part is None:
            skipped.append((r, reason))
            continue
        if engines and r["engine"] not in engines:
            continue
        runnable.append(r)
    engine_order: list[str] = []
    for r in runnable:
        if r["engine"] not in engine_order:
            engine_order.append(r["engine"])
    max_reps = max((row_reps(r) for r in runnable), default=0)
    reps = [rep] if rep is not None else list(range(max_reps))
    rows_by_rep = {k: [r for r in runnable if k < row_reps(r)] for k in reps}
    rows_by_rep = {k: v for k, v in rows_by_rep.items() if v}
    jobs = [] if profile_only else plan_jobs(rows_by_rep, engine_order, pin, batch)
    if profile_rep and runnable:
        # One extra profile job per (engine, group, chunk), after the timed jobs; its rows never
        # reach the table. --profile-engines limits them to the listed engines (default: all).
        prof_rows = [
            r for r in runnable if not profile_engines or r["engine"] in profile_engines
        ]
        if prof_rows:
            jobs += plan_jobs({0: prof_rows}, engine_order, pin, batch, profile=True)
    jobs = one_lane(jobs)
    return Plan(batch, runnable, skipped, engine_order, jobs)


def back_to_back(jobs: list[Job]) -> int:
    """Consecutive jobs on the same engine across a rep boundary (reps of one cell adjacent)."""
    n = 0
    for a, b in zip(jobs, jobs[1:], strict=False):
        if a.engine == b.engine and a.rep != b.rep:
            n += 1
    return n


def parse_status(text: str) -> list[tuple[str, str]]:
    """(state, job id) for every active job in `gpuq status` output."""
    out = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        state = parts[0]
        if state in ACTIVE_STATES or state.startswith("wait-"):
            ids = [p for p in parts if JOB_ID_RE.fullmatch(p)]
            if ids:
                out.append((state, ids[0]))
    return out


def foreign_jobs(status_text: str) -> list[tuple[str, str]]:
    """gpuq prints job ids as <seq>-<label>; our labels start with fullcmp-, so match the label."""
    return [(s, j) for s, j in parse_status(status_text) if "-fullcmp-" not in f"-{j}"]


# ---------------------------------------------------------------------------
# Audit manifest and reps
# ---------------------------------------------------------------------------


def comparison_group(row: dict) -> str:
    """Rows that share a group must share the prompt. A smoke row's prompt variant is part of the
    prompt, so each variant is its own group (regression, e2e 2026-11-03: variants 0 and 1 of one
    kind shared a group and the provenance guard reported their different prompts)."""
    base = f"{row['batch']}.{row['ctx']}.{row['prompt_kind']}.c{row['conc']}"
    # a thinking or image cell sends a different request (template switch, image parts): own group
    if row.get("thinking") not in (None, "off"):
        base += f".th-{row['thinking']}"
    if row.get("media") not in (None, "none"):
        base += f".{row['media']}"
    if "prompt_variant" in row:
        return f"{base}.v{row['prompt_variant']}"
    return base


def census_pins(pin: dict) -> dict:
    """Every engine's pin (fullcmp_audit_manifest.build_pins over census.json), so the audit
    finds a pin for each engine in the batch. Reads the census; fails closed if it is missing."""
    import fullcmp_audit_manifest as fam

    census = json.loads((RUN_DIR / "census.json").read_text())
    return fam.build_pins(census, pin)


def fam_phase_names() -> dict:
    """The audit's phase names for manifest phases (fullcmp_audit_manifest.PHASE_NAMES)."""
    import fullcmp_audit_manifest as fam

    return fam.PHASE_NAMES


def expected_records(row: dict) -> int:
    """Expected request-record rows in ONE rep's file (the audit checks each rep file on its own).
    Decode: one record per planned phase. Conc (and mixed, conc 8 = one long + 7 short): CONC_TRIALS
    records, each holding conc requests. Real-matrix rows get the same counts: they returned None
    before 2026-11-03, and the record_count guard then failed every real cell ('expected None')."""
    if int(row["conc"]) > 1:
        return int(row["conc"]) * CONC_TRIALS
    return len(row.get("phases") or ())


def _expected_spec_mode(engine: str) -> str | None:
    try:
        hid = bench_engines.tfbench_engine(engine)
    except KeyError:
        return None
    return bench_engines.ENGINES[hid].expected_mode


def _weight_group(engine: str) -> str | None:
    import fullcmp_audit_manifest as fam

    return fam.WEIGHT_GROUP.get(engine)


def batch_controls(smoke: bool) -> dict:
    """The fairness controls of a real batch: the ctl-1103 results (A/A, injected slowdown, injected
    flip), read from their verdict files by fullcmp_audit_manifest.load_controls. A smoke batch is a
    harness check and carries none. A missing or failing control file yields {"error": ...}, so the
    fairness_controls guard fails closed with that reason (never a silent pass)."""
    if smoke:
        return {}
    try:
        import fullcmp_audit_manifest as fam

        controls, _ = fam.load_controls()
        return controls
    except Exception as exc:  # fail closed: the guard reports the error text
        return {"error": f"{type(exc).__name__}: {exc}"}


def audit_scope_rows(rows: list[dict], batch: str, plan) -> list[dict]:
    """The manifest rows the audit expects. A cell of this run's batch is expected only when this run
    planned it (plan.runnable: --engines, --cells and the status / part filters applied), so an engine
    left out of the run (lmstudio: not in --engines, never started) expects no file. Earlier audited
    batches keep their rows, minus the engines the harness cannot start at all (bench_engines stubs)."""
    ran = {(r["engine"], r["id"]) for r in plan.runnable}
    out = []
    for r in rows:
        if bench_engines.stub_reason(r.get("engine")) is not None:
            continue
        if r.get("batch") == batch and (r.get("engine"), r.get("id")) not in ran:
            continue
        out.append(r)
    return out


def audit_manifest(
    rows: list[dict],
    batches: list[str],
    pin: dict,
    engine_order: list[str],
    profile_engines=None,
) -> dict:
    """Expected-cell manifest for fullcmp_audit (its schema, FULLCMP_SCHEMA["manifest"]).
    Fields the driver cannot know (per-engine pins other than yunshu, controls, expected records,
    spec mode, weight groups) are left out or null, so the audit fails closed on them."""
    cells, groups = [], {}
    unsupported = []
    for r in rows:
        if r.get("batch") not in batches:
            continue
        if r.get("status") == "unsupported" and r.get("table") != "behaviour":
            # the census says this cell cannot run on the engine (fullcmp_manifest.cell_status, e.g. a restart
            # cell of an engine with no disk tier): an explicit status, no measurement expected. The audit
            # accepts it only with that evidence (a restart cell of a disk-tier engine must be measured).
            unsupported.append(
                {
                    "engine": r["engine"],
                    "cell": r["id"],
                    "reason": r.get("reason"),
                    "turns": r.get("turns"),
                }
            )
            continue
        if r.get("status") != "unverified":
            continue
        if harness_part(r)[0] is None:
            continue
        grp = comparison_group(r)
        cells.append(
            {
                "engine": r["engine"],
                "model": r["model"],
                "column": f"{r['ctx']}/{r['prompt_kind']}/c{r['conc']}/o{r['out_len']}",
                "conc": int(r["conc"]),
                "cell": r["id"],
                "group": grp,
                "ctx": r["ctx_tokens"],
                "kind": r["prompt_kind"],
                "thinking": r.get("thinking") or "off",
                "media": r.get("media") or "none",
                "prompt_id": prompt_id(r),
                "max_tokens": r["out_len"],
                # manifest phase names -> the audit's (fu -> turn2): the records carry the audit's
                # a concurrent cell records one record per trial: its planned phase is the record
                # part itself (conc, or mixed for the mixed-load cell), not the manifest's phases
                "phases": (
                    ["mixed" if r.get("turns") == "mixed" else "conc"]
                    if int(r["conc"]) > 1
                    else [fam_phase_names().get(p, p) for p in r.get("phases") or ()]
                ),
                "expected_records": expected_records(r),
                # Same fields fullcmp_audit_manifest.build_manifest writes: the engine's expected
                # spec mode (bench_engines) and its weight group. Null only when the engine
                # declares none, and the audit then reports it (fail closed).
                "spec_mode": _expected_spec_mode(r["engine"]),
                "weight_group": _weight_group(r["engine"]),
            }
        )
        groups.setdefault(grp, [])
        if r["engine"] not in groups[grp]:
            groups[grp].append(r["engine"])
    ordered = {
        g: {"order": [e for e in engine_order if e in es]} for g, es in groups.items()
    }
    return {
        "run_id": RUN_ID,
        # engines whose cells must carry a profile rep under --full (None: every engine)
        "profile_required_engines": sorted(profile_engines)
        if profile_engines
        else None,
        # A smoke manifest is a harness check, not a table: the audit then skips the A/A and
        # injected-delay controls (fullcmp_audit.check_fairness_controls). Real batches never set it.
        "smoke": any(b == "SMOKE" for b in batches),
        "reps": max(
            (row_reps(r) for r in rows if r.get("batch") in batches), default=1
        ),
        "pins": census_pins(pin),
        "yunshu": {"git_sha": pin["sha"], "python": pin["python_executable"]},
        "yunshu_pins": yunshu_pins(),
        "controls": batch_controls(any(b == "SMOKE" for b in batches)),
        "groups": ordered,
        "cells": cells,
        "unsupported": unsupported,
        "behaviour": behaviour_expectations(rows, batches),
    }


def behaviour_expectations(rows: list[dict], batches: list[str]) -> dict:
    """B4 expectations for fullcmp_audit.check_behaviour: {engine: {check: status}}. A row the
    census marks unsupported expects "unsupported" (the route must answer 404); an unverified one
    expects "pass". Rows of other batches are left out."""
    out: dict = {}
    for r in rows:
        if r.get("table") != "behaviour" or r.get("batch") not in batches:
            continue
        want = "unsupported" if r.get("status") == "unsupported" else "pass"
        out.setdefault(r["engine"], {})[r["check"]] = want
    return out


def parse_need_rep3(stdout: str) -> list[tuple[str, str]]:
    out = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        rec = json.loads(line)
        if rec.get("status") == "need_rep3":
            out.append((rec["engine"], rec["cell"]))
    return out


# ---------------------------------------------------------------------------
# Side effects (only in run / preflight phases)
# ---------------------------------------------------------------------------


REAL_GPUQ_DIR = host.GPUQ_DIR_DEFAULT
FAKE_PREFIX = "/fake/"


class RealQueueRefused(RuntimeError):
    """A submit (or a driver run) would reach the real GPU queue from a test, or a fake tree path."""


def refuse_real_queue(env: dict | None = None) -> None:
    """Fail closed before any gpuq submission: under pytest the queue dir must not be the real one
    (2026-11-04: a unit test submitted five real jobs), and no environment value may be a /fake/ path."""
    env = dict(os.environ) if env is None else env
    gdir = env.get("GPUQ_DIR", GPUQ_DIR_DEFAULT)
    if "PYTEST_CURRENT_TEST" in env and os.path.realpath(gdir) == REAL_GPUQ_DIR:
        raise RealQueueRefused(
            f"refusing: a test would submit to the real GPU queue ({gdir})"
        )
    fake = sorted(k for k, v in env.items() if str(v).startswith(FAKE_PREFIX))
    if fake:
        raise RealQueueRefused(f"refusing: fake path in the environment: {fake}")
    if "TFB_STUB_SERVER" in env:
        # the stub exemption (tfbench skips the per-cell quiet refusal) must never reach a real batch
        raise RealQueueRefused(
            "refusing: TFB_STUB_SERVER is set: a stub run may not submit a real batch"
        )


def gpuq_env() -> dict:
    env = dict(os.environ)
    env.setdefault("GPUQ_DIR", GPUQ_DIR_DEFAULT)
    return env


def run_capture(argv: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True, env=gpuq_env())


def gpuq_status_text() -> str:
    return run_capture([GPUQ, "status"]).stdout


def swap_gate(batch: str) -> int:
    PREFLIGHT_DIR.mkdir(parents=True, exist_ok=True)
    out = PREFLIGHT_DIR / f"swap_{batch}.json"
    inner = [
        "env",
        f"PYTHONPATH={SCRIPTS.parent.parent / 'python'}",
        HARNESS_PY,
        str(PREFLIGHT),
        "--out",
        str(out),
    ]
    if INLINE:  # already inside a gpuq job: run the preflight here (no nested queue)
        print(f"preflight swap_stable (inline): {shlex.join(inner)}", flush=True)
        try:
            return subprocess.run(
                inner, env=gpuq_env(), timeout=float(PREFLIGHT_TIMEOUT_MIN) * 60
            ).returncode
        except subprocess.TimeoutExpired:
            return 1
    argv = [
        GPUQ,
        "run",
        "--short",
        "--serving-ok",
        "--timeout",
        PREFLIGHT_TIMEOUT_MIN,
        "--label",
        # unique per invocation: gpuq refuses a duplicate active label, so a second run of the
        # same batch while a first preflight is queued would be refused at submit
        f"fullcmp-preflight-{batch}-{uuid.uuid4().hex[:8]}",
        "--",
        *inner,
    ]
    print(f"preflight swap_stable: {shlex.join(argv)}", flush=True)
    return subprocess.run(argv, env=gpuq_env()).returncode


def self_check(jobs: list[Job]) -> dict[str, list[str]]:
    """CPU only, no queue: writes each job's wrapper and runs gpuq's own preflight on the argv
    that gpuq submit receives (scripts/dev/gpuq_preflight.preflight), plus the job body check.
    Returns {label: problems}; an empty dict means every job would pass gpuq's preflight."""
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "dev"))
    import gpuq_preflight

    bad: dict[str, list[str]] = {}
    for job in jobs:
        write_wrapper(job)
        problems = gpuq_preflight.preflight(job.cmd, str(REPO_ROOT), dict(os.environ))
        problems += script_problems(job.script)
        if problems:
            bad[job.label] = problems
    return bad


def submit_all(jobs: list[Job]) -> tuple[list[str], int]:
    if (
        INLINE
    ):  # submits one gpuq job per slot: a nested queue, which inline mode never creates
        raise RuntimeError(
            "submit_all nests gpuq; inline mode runs jobs with submit_sequential"
        )
    ids, bad = [], 0
    for job in jobs:
        refuse_real_queue(gpuq_env())
        write_wrapper(job)
        res = subprocess.run(
            job.submit_argv(),
            capture_output=True,
            text=True,
            env=gpuq_env(),
            cwd=str(REPO_ROOT),
        )
        if res.returncode != 0 or not res.stdout.strip():
            # a refused submit stops the batch: nothing after it is queued, and the caller exits
            print(
                f"SUBMIT REFUSED label={job.label} rc={res.returncode}: {res.stderr.strip()}",
                file=sys.stderr,
            )
            bad += 1
            break
        jid = res.stdout.strip().splitlines()[-1]
        ids.append(jid)
        JOB_OF_ID[jid] = job
        print(
            f"submitted {jid} ({job.est_min:.1f} min, {len(job.cells)} cells)",
            flush=True,
        )
    return ids, bad


JOB_OF_ID: dict[
    str, Job
] = {}  # submitted job id -> its Job (engine, label) for the summary


def job_record(jid: str, env: dict | None = None) -> dict:
    """gpuq's own record of a job ($GPUQ_DIR/jobs/<id>.json): state and rc. {} when unreadable."""
    root = Path((env or gpuq_env()).get("GPUQ_DIR", GPUQ_DIR_DEFAULT))
    for d in (
        root / "jobs",
        root / "jobs" / "archive",
    ):  # finished jobs older than GPUQ_ARCHIVE_DAYS are archived
        try:
            return json.loads((d / f"{jid}.json").read_text())
        except (OSError, ValueError):
            continue
    return {}


def job_summary(
    ids: list[str], env: dict | None = None
) -> list[tuple[str, str, object, str, bool]]:
    """(job id, engine, rc, state, ok) per job. ok only for state done with rc 0; no record = failed."""
    rows = []
    for jid in ids:
        rec = job_record(jid, env)
        job = JOB_OF_ID.get(jid)
        engine = job.engine if job else str(rec.get("label", "?"))
        state, rc = rec.get("state", "missing"), rec.get("rc")
        rows.append((jid, engine, rc, state, state == "done" and rc == 0))
    return rows


# A quiet-gate refusal (rc 3: a system scan such as XProtect holds the CPU) is not a failure: the same
# planned slot is resubmitted after a back-off, up to MAX_TRIES attempts. Any other rc is final.
QUIET_REFUSED_RC = 3
RETRY_BACKOFF_MIN = (5, 10, 20, 20, 20)
MAX_TRIES = 6
RETRY_LOG = QUIET_DIR / "retries.jsonl"


def quiet_holders(label: str) -> list:
    """The foreign holders the in-job gate recorded for this label (its last refused attempt)."""
    path = QUIET_DIR / f"{label}.jsonl"
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return []
    for line in reversed(lines):
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not rec.get("ok", True):
            return list(rec.get("holders") or [])
    return []


def retry_job(job: Job, attempt: int, pin: dict, cells=None, tag: str = "retry") -> Job:
    """The same planned slot under a new label (<label>-<tag><attempt>): new wrapper, new gate log.
    cells: the cells the retry runs (default: the job's own)."""
    label = f"{job.label}-{tag}{attempt}"
    profile = "profile" in job.flags
    cells = list(job.cells if cells is None else cells)
    return dataclasses.replace(
        job,
        label=label,
        cells=cells,
        cmd=job_command(cells, job.rep, pin, label, profile=profile),
        script=job_script(cells, job.rep, pin, label, profile=profile),
        flags=[*job.flags, "retry"],
    )


def cell_complete(engine: str, cell_id: str, rep: int) -> bool:
    """A cell's raw file exists and holds its part_done record (the cell finished)."""
    path = raw_path(engine, cell_id, rep)
    try:
        return '"part": "part_done"' in path.read_text()
    except OSError:
        return False


def remaining_cells(job: Job) -> list[dict]:
    """The cells of a job that did not finish: a quiet refusal stops the chain, and the finished
    cells must not run again (their raw files are the record). Profile jobs rerun all of their cells."""
    if "profile" in job.flags:
        return list(job.cells)
    return [c for c in job.cells if not cell_complete(c["engine"], c["id"], job.rep)]


SUPERSEDED_TAG = ".superseded-"  # same marker as fullcmp_audit.SUPERSEDED_TAG


def quiet_flagged(raw_root: Path, manifest: dict) -> list:
    """(cell file, violations) for every cell file whose quiet snapshots fail the audit's rule."""
    import fullcmp_audit as fa

    run = fa.load_run(raw_root, manifest)
    flagged = []
    for cf in run.files:
        verdict = fa.check_quiet_machine(fa.Run(manifest, [cf], [], [], []))
        if verdict.violations:
            flagged.append((cf, verdict.violations))
    return flagged


def requeue_quiet_flagged(plan: Plan, pin: dict, raw_root: Path, manifest: dict) -> int:
    """Rerun each quiet-flagged cell in its own slot (label -qretry1). The flagged file is renamed to
    <cell>-rN.superseded-1.jsonl (kept as evidence; the audit skips superseded files), so the rerun
    writes the cell's own file. A cell flagged again (a superseded file exists) fails the batch.
    Returns the number of failures."""
    import fullcmp_audit as fa

    failures, jobs = 0, []
    for cf, violations in quiet_flagged(raw_root, manifest):
        engine, cell_id, rep = cf.cell["engine"], cf.cell["cell"], cf.rep
        if any(cf.path.parent.glob(f"{cf.path.stem}{SUPERSEDED_TAG}[0-9]*")):
            print(
                f"QUIET FLAGGED TWICE {cell_id} r{rep}: {violations}; the batch fails",
                flush=True,
            )
            failures += 1
            continue
        target = cf.path.with_name(f"{cf.path.stem}{SUPERSEDED_TAG}1.jsonl")
        cf.path.rename(target)
        tel = fa.telemetry_path(cf.path)
        if tel.exists():
            tel.rename(
                tel.with_name(
                    tel.name.replace(
                        ".telemetry.jsonl", f"{SUPERSEDED_TAG}1.telemetry.jsonl"
                    )
                )
            )
        print(
            f"QUIET FLAGGED {cell_id} r{rep}: {violations}; requeued as -qretry1",
            flush=True,
        )
        row = next(
            r for r in plan.runnable if r["engine"] == engine and r["id"] == cell_id
        )
        base = plan_jobs({rep: [row]}, [engine], pin, plan.batch)[0]
        jobs.append(retry_job(base, 1, pin, tag="qretry"))
    if jobs:
        _ids, failed = submit_sequential(jobs, pin, retry_log=RETRY_LOG)
        failures += failed
    return failures


RERUN_TAG = f"{SUPERSEDED_TAG}fail1"  # a failed cell's first record, kept as evidence (the audit skips superseded files)

CELL_FILE_SUFFIXES = (".jsonl", ".telemetry.jsonl", ".server.log")


def supersede_cell_files(path: Path, tag: str) -> list[Path]:
    """Rename a cell's record, telemetry and server log to <stem>.superseded-<tag><N>.* with the first N that is
    free for all of them, so an earlier superseded copy is never overwritten (kept as evidence; the audit skips
    superseded files). Returns the new paths."""
    stem = path.name[: -len(".jsonl")]
    n = 1
    while any(
        path.with_name(f"{stem}{SUPERSEDED_TAG}{tag}{n}{sfx}").exists()
        for sfx in CELL_FILE_SUFFIXES
    ):
        n += 1
    moved = []
    for sfx in CELL_FILE_SUFFIXES:
        src = path.with_name(stem + sfx)
        if src.exists():
            dst = path.with_name(f"{stem}{SUPERSEDED_TAG}{tag}{n}{sfx}")
            src.rename(dst)
            moved.append(dst)
    return moved


def supersede_selected(plan: Plan) -> int:
    """--cells re-run (real-1104 B2 fix, 2026-11-07): every selected cell x rep that already has files is superseded
    first, because a fullcmp cell refuses to overwrite a record (fullcmp_provenance). Returns the cells moved."""
    moved = 0
    for job in plan.jobs:
        if "profile" in job.flags:
            continue
        for c in job.cells:
            path = raw_path(c["engine"], c["id"], job.rep)
            if any(
                path.with_name(path.name[: -len(".jsonl")] + sfx).exists()
                for sfx in CELL_FILE_SUFFIXES
            ):
                supersede_cell_files(path, "fix")
                moved += 1
    return moved


def rerun_failed_cells(plan: Plan, pin: dict, submit=None) -> tuple[list[str], int]:
    """Once, at the end of the batch and from the same snapshot: every cell of a (non-profile) job that has no complete
    record (it failed, was aborted, or never ran) goes into one job per original slot, labelled <slot>-rerun1, appended
    after every planned slot. The failed first record is renamed <cell>-rN.superseded-fail1.* (kept as evidence).
    A cell still incomplete after the rerun is a failure of the batch (no third attempt). Returns the rerun job ids
    and the number of cells still incomplete."""
    submit = submit or submit_sequential
    jobs = []
    for job in plan.jobs:
        if "profile" in job.flags:
            continue
        todo = remaining_cells(job)
        if not todo:
            continue
        for c in todo:
            supersede_cell_files(
                raw_path(c["engine"], c["id"], job.rep), "fail"
            )  # fail1, fail2, ...: never overwrites
        print(
            f"RERUN {job.label}: {len(todo)} cell(s) without a complete record: {[c['id'] for c in todo]}",
            flush=True,
        )
        jobs.append(retry_job(job, 1, pin, cells=todo, tag="rerun"))
    ids = []
    if jobs:
        ids, _failed = submit(jobs, pin, retry_log=RETRY_LOG)
    still = sum(
        len(remaining_cells(job)) for job in plan.jobs if "profile" not in job.flags
    )
    return ids, still


def submit_sequential(
    jobs: list[Job],
    pin: dict,
    run_one=None,
    sleep=time.sleep,
    retry_log: Path | None = None,
) -> tuple[list[str], int]:
    """Each planned slot runs to completion before the next is submitted, so the queue never holds a
    later slot ahead of an earlier one (gpuq orders pending jobs by priority, lane and owner). A
    quiet-gate refusal (rc 3) resubmits the same slot after the back-off, with the foreign holders
    logged; the gate refuses before any cell runs, so a refused attempt writes no raw. Returns the
    job ids run and the number of slots that failed for good."""
    run_one = run_one or _submit_and_wait
    ids, failed = [], 0
    for job in jobs:
        current = job
        for attempt in range(MAX_TRIES):
            jid, rc, state = run_one(current)
            ids.append(jid)
            if rc == 0 and state == "done":
                break
            if rc != QUIET_REFUSED_RC or attempt + 1 == MAX_TRIES:
                failed += 1
                print(
                    f"slot {job.label}: failed rc={rc} state={state} (attempt {attempt})",
                    flush=True,
                )
                break
            todo = remaining_cells(current)
            if not todo:
                failed += 1
                print(
                    f"slot {job.label}: quiet refusal with no cell left to run",
                    flush=True,
                )
                break
            holders = quiet_holders(current.label)
            wait_min = RETRY_BACKOFF_MIN[min(attempt, len(RETRY_BACKOFF_MIN) - 1)]
            record = {
                "slot": job.label,
                "attempt": attempt,
                "label": current.label,
                "rc": rc,
                "state": state,
                "holders": holders,
                "backoff_min": wait_min,
            }
            print(
                f"QUIET REFUSED {current.label}: holders {holders}; retry in {wait_min} min",
                flush=True,
            )
            if retry_log is not None:
                retry_log.parent.mkdir(parents=True, exist_ok=True)
                with open(retry_log, "a") as fh:
                    fh.write(json.dumps(record) + "\n")
            sleep(wait_min * 60)
            current = retry_job(job, attempt + 1, pin, cells=todo)
            write_wrapper(current)
    return ids, failed


def run_inline(job: Job) -> tuple[str, object, str]:
    """--inline: run the job's own command in this process's gpuq job (no `gpuq submit`). The body is the
    same wrapper gpuq would run; GPUQ_JOB_ID is a per-job id (the outer job's id + the label), so each
    cell's provenance and the audit's one-HOME-per-job guard still see one job per planned slot. The
    timeout is the job's own gpuq timeout: on expiry the job gets SIGINT (its trap stops the servers,
    as gpuq does) and is reported as "timeout". There is no gpuq stall watch in this mode."""
    write_wrapper(job)
    jid = f"{os.environ.get('GPUQ_JOB_ID') or 'inline'}/{job.label}"
    JOB_OF_ID[jid] = job
    print(f"inline {jid} ({job.est_min:.1f} min, {len(job.cells)} cells)", flush=True)
    env = gpuq_env()
    env["GPUQ_JOB_ID"] = jid
    proc = subprocess.Popen(job.cmd, env=env, cwd=str(REPO_ROOT))
    try:
        rc = proc.wait(timeout=job.timeout_min * 60)
    except subprocess.TimeoutExpired:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        return jid, None, "timeout"
    return jid, rc, "done" if rc == 0 else "failed"


def _submit_and_wait(job: Job) -> tuple[str, object, str]:
    """Submit one job, block until gpuq is done with it, return (job id, rc, state)."""
    if INLINE:
        return run_inline(job)
    refuse_real_queue(gpuq_env())
    write_wrapper(job)
    res = subprocess.run(
        job.submit_argv(),
        capture_output=True,
        text=True,
        env=gpuq_env(),
        cwd=str(REPO_ROOT),
    )
    if res.returncode != 0 or not res.stdout.strip():
        print(
            f"SUBMIT REFUSED label={job.label} rc={res.returncode}: {res.stderr.strip()}",
            file=sys.stderr,
        )
        return "", "submit", "refused"
    jid = res.stdout.strip().splitlines()[-1]
    JOB_OF_ID[jid] = job
    print(
        f"submitted {jid} ({job.est_min:.1f} min, {len(job.cells)} cells)", flush=True
    )
    wait_all([jid])
    _, _, rc, state, _ = job_summary([jid])[0]
    return jid, rc, state


def wait_all(ids: list[str]) -> int:
    """One blocking gpuq wait, then every job's own rc and state: a per-job table, and nonzero if ANY
    job failed or timed out (the wait's exit code alone reported one failure for six)."""
    if not ids:
        return 0
    env = gpuq_env()
    res = subprocess.run([GPUQ, "wait", *ids], env=env)
    rows = job_summary(ids, env)
    print("job id | engine | rc | state", flush=True)
    for jid, engine, rc, state, _ok in rows:
        print(f"{jid} | {engine} | {rc} | {state}", flush=True)
    failing = sorted({engine for _jid, engine, _rc, _st, ok in rows if not ok})
    bad = sum(1 for row in rows if not row[4])
    if failing:
        print(
            f"FAILED: {bad} of {len(ids)} job(s) failed or timed out; engines: {', '.join(failing)}",
            file=sys.stderr,
            flush=True,
        )
    return 1 if (res.returncode != 0 or failing) else 0


def run_audit(raw_root: Path, manifest_path: Path) -> int:
    return subprocess.run(
        [
            HARNESS_PY,
            str(AUDIT),
            "--root",
            str(raw_root),
            "--manifest",
            str(manifest_path),
        ],
        env=gpuq_env(),
    ).returncode


def rep3_present(raw_root: Path, row: dict) -> bool:
    """A cell's rep-3 result file exists and is non-empty (<raw>/<engine>/<cell>-r2.jsonl)."""
    f = Path(raw_root) / row["engine"] / f"{row['id']}-r{REP3_INDEX}.jsonl"
    return f.is_file() and f.stat().st_size > 0


def run_reps(raw_root: Path, manifest_path: Path) -> list[tuple[str, str]]:
    res = subprocess.run(
        [
            HARNESS_PY,
            str(REPS),
            "--results-dir",
            str(raw_root),
            "--thresholds",
            str(THRESH_PATH),
            "--manifest",
            str(manifest_path),
        ],
        capture_output=True,
        text=True,
        env=gpuq_env(),
    )
    print(res.stderr, end="", file=sys.stderr)
    if res.returncode != 0:
        raise RuntimeError(f"fullcmp_reps failed (rc {res.returncode})")
    return parse_need_rep3(res.stdout)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def print_plan(plan: Plan) -> None:
    print(
        f"batch {plan.batch}: {len(plan.runnable)} runnable rows, {len(plan.skipped)} skipped"
    )
    print(f"engine rotation order (rep 0): {', '.join(plan.engine_order)}")
    for row, reason in plan.skipped:
        print(f"SKIP {row['id']}: {reason}")
    for job in plan.jobs:
        flags = " [over-cap: above 20 min, refused]" if job.over_cap else ""
        flags += (
            " [over-margin: above the 70% limit, run alone]" if job.over_margin else ""
        )
        print(f"JOB {job.label}{flags}")
        print(f"  group: {job.engine}/{job.group} rep {job.rep}")
        print(f"  cells: {' '.join(job.cell_ids)}")
        b = job.budget
        print(
            f"  budget_min: startup {b['startup']:.2f} gate_pre {b['gate_pre']:.2f} "
            f"cells {b['cells']:.2f} post {b['post']:.2f} finalize {b['finalize']:.2f} "
            f"shutdown {b['shutdown']:.2f} total {b['total']:.2f}"
        )
        print(
            f"  est_min: {job.est_min:.2f} timeout_min: {job.timeout_min:g} "
            f"stall_min: {job.stall_min:g} lane: {job.lane}"
        )
        print(f"  command: {shlex.join(job.submit_argv())}")
    total = sum(j.est_min for j in plan.jobs)
    print(
        f"TOTAL {plan.batch}: {len(plan.jobs)} jobs, {total:.1f} min = {total / 60:.2f} h "
        f"(back-to-back same-engine across rep boundaries: {back_to_back(plan.jobs)})"
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


HARNESS_WORK = host.FULLCMP_ROOT / "harness"  # snapshots: harness-<HEAD7>/
HARNESS_COMMIT = (
    ""  # set by use_harness(): the snapshot's commit (tfbench header: harness_commit)
)
HARNESS_TREE = ""  # the snapshot's HEAD^{tree} (tfbench header: harness_tree_sha)
HARNESS_ARCHIVE = (
    "scripts/research",
    "scripts/dev",
    "python",
    "tests/__init__.py",
    "tests/unit",
    "tests/support",
    "tests/fixtures",
)
HARNESS_DIRTY_PATHS = HARNESS_ARCHIVE


class HarnessDirty(RuntimeError):
    """The live worktree has uncommitted harness changes: nothing may be submitted from it."""


def _git(args: list[str], repo: Path) -> bytes:
    return subprocess.run(
        ["git", *args], cwd=str(repo), capture_output=True, check=True
    ).stdout


def live_dirty_paths(repo: Path = REPO_ROOT) -> list[str]:
    out = _git(["status", "--porcelain", "--", *HARNESS_DIRTY_PATHS], repo).decode()
    return [line for line in out.splitlines() if line.strip()]


def existing_snapshot(path: Path, repo: Path = REPO_ROOT) -> Path:
    """An already frozen snapshot (harness-<commit7>/) reused as it is: its files must still hash to the blobs git holds
    for the commit it records (verify_snapshot). A later profile batch runs from the SAME snapshot as the timed batch it
    profiles, whatever HEAD has become since. Raises HarnessDirty when it is not a valid snapshot."""
    dest = Path(path)
    if not (dest / ".snapshot_commit").is_file():
        raise HarnessDirty(f"{dest} is not a harness snapshot (no .snapshot_commit)")
    verify_snapshot(dest, repo)
    return dest


def snapshot_harness(work: Path, repo: Path = REPO_ROOT) -> Path:
    """Freeze the harness at HEAD into work/harness-<HEAD7>/ (read-only, reused when it exists for
    the same commit, never deleted). Refuses when the live worktree has uncommitted harness changes
    or the snapshot's recorded commit does not match HEAD."""
    import io
    import tarfile

    dirty = live_dirty_paths(repo)
    if dirty:
        raise HarnessDirty(
            "live worktree has uncommitted harness changes (commit or stash first): "
            + "; ".join(dirty[:8])
        )
    head = _git(["rev-parse", "HEAD"], repo).decode().strip()
    dest = Path(work) / f"harness-{head[:7]}"
    marker = dest / ".snapshot_commit"
    if not marker.exists():
        tmp = Path(work) / f".tmp-{head[:7]}-{os.getpid()}"
        if tmp.exists():
            raise HarnessDirty(f"snapshot temp dir already exists: {tmp}")
        tmp.mkdir(parents=True)
        data = _git(["archive", "--format=tar", head, *HARNESS_ARCHIVE], repo)
        with tarfile.open(fileobj=io.BytesIO(data)) as tf:
            tf.extractall(tmp)
        (tmp / ".snapshot_commit").write_text(head + "\n")
        tree = _git(["rev-parse", "HEAD^{tree}"], repo).decode().strip()
        (tmp / ".snapshot_tree").write_text(tree + "\n")
        manifest, excluded = _tree_blobs(head, repo)
        for (
            name
        ) in excluded:  # the tar extract wrote them: drop before the set is fixed
            victim = tmp / name
            if victim.is_file() or victim.is_symlink():
                victim.unlink()
        (tmp / ".snapshot_manifest").write_bytes(
            b"".join(
                os.fsencode(f"{blob}\t{path}\n")
                for path, blob in sorted(manifest.items())
            )
        )
        (tmp / ".snapshot_excluded").write_bytes(
            b"".join(os.fsencode(p) + b"\n" for p in sorted(excluded))
        )
        for dirpath, dirnames, filenames in os.walk(tmp):
            for name in dirnames + filenames:
                p = Path(dirpath) / name
                os.chmod(p, p.stat().st_mode & ~0o222)
        os.rename(
            tmp, dest
        )  # before the chmod: some macOS hosts refuse to rename a read-only dir
        os.chmod(dest, dest.stat().st_mode & ~0o222)
    if marker.read_text().strip() != head:
        raise HarnessDirty(
            f"snapshot {dest} records {marker.read_text().strip()}, HEAD is {head}"
        )
    verify_snapshot(dest, repo)
    return dest


# A path with a control character, a newline, a quote, a backslash, '|' or '$' is not a harness
# file: it is a mangled name (a shell substitution that became a file). Such entries are excluded
# from the snapshot set and logged in .snapshot_excluded, never silently copied or compared.
JUNK_PATH = re.compile(rb'[\x00-\x1f\x7f"\\|$]')


def _tree_blobs(commit: str, repo: Path) -> tuple[dict[str, str], list[str]]:
    """(path -> blob id, excluded paths) of every harness file at `commit`. NUL-separated listing:
    names are raw bytes, never quoted. Paths are kept as os.fsdecode strings (surrogateescape)."""
    raw = _git(["ls-tree", "-r", "-z", commit, "--", *HARNESS_ARCHIVE], repo)
    blobs, excluded = {}, []
    for entry in raw.split(b"\x00"):
        if not entry:
            continue
        meta, path_b = entry.split(b"\t", 1)
        if JUNK_PATH.search(path_b):
            excluded.append(os.fsdecode(path_b))
            continue
        blobs[os.fsdecode(path_b)] = meta.split()[2].decode()
    return blobs, excluded


def _file_blobs(root: Path, paths: list[str], repo: Path) -> dict[str, str]:
    """path -> blob id of the files under root, hashed by git itself (git hash-object)."""
    if not paths:
        return {}
    feed = b"".join(os.fsencode(str(root / p)) + b"\n" for p in paths)
    res = subprocess.run(
        ["git", "hash-object", "--stdin-paths"],
        cwd=str(root),
        input=feed,
        capture_output=True,
        check=True,
    )
    return dict(zip(paths, res.stdout.decode().split()))


def verify_snapshot(dest: Path, repo: Path = REPO_ROOT) -> None:
    """Proof that the snapshot is HEAD: its files hash to the blob ids git holds for HEAD, its
    manifest matches the tree, and no file was added, removed or edited. Raises HarnessDirty."""
    dest = Path(dest)
    manifest_path = dest / ".snapshot_manifest"
    try:
        recorded = {}
        for line in manifest_path.read_text().splitlines():
            blob, path = line.split("\t", 1)
            recorded[path] = blob
        head = (dest / ".snapshot_commit").read_text().strip()
    except OSError as exc:
        raise HarnessDirty(
            f"snapshot {dest} has no readable manifest/commit: {exc}"
        ) from exc
    if _tree_blobs(head, repo)[0] != recorded:
        raise HarnessDirty(
            f"snapshot manifest {manifest_path} does not match git's tree at {head[:7]}"
        )
    present = []
    for dirpath, _dirs, files in os.walk(dest):
        for name in files:
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, dest)
            if not os.path.basename(rel).startswith(".snapshot_"):
                present.append(rel)
    present.sort()
    if present != sorted(recorded):
        extra = sorted(set(present) - set(recorded))
        missing = sorted(set(recorded) - set(present))
        raise HarnessDirty(
            f"snapshot file set differs: extra {extra[:5]} missing {missing[:5]}"
        )
    actual = _file_blobs(dest, present, repo)  # hashed by git from raw bytes
    bad = [p for p in present if actual[p] != recorded[p]]
    if bad:
        raise HarnessDirty(f"snapshot files differ from HEAD: {bad[:8]}")


def snapshot_tree(root: Path) -> str:
    return (Path(root) / ".snapshot_tree").read_text().strip()


def use_harness(root: Path) -> None:
    """Point every job-building path at the snapshot. HARNESS_PY (the venv) and the pinned Yunshu
    tree are not harness code and stay as they are."""
    global \
        SCRIPTS, \
        TFBENCH, \
        AUDIT, \
        REPS, \
        PREFLIGHT, \
        QUIET, \
        PROFILE_SCRIPT, \
        HARNESS_COMMIT, \
        HARNESS_TREE
    SCRIPTS = Path(root) / "scripts" / "research"
    TFBENCH = SCRIPTS / "tfbench.py"
    AUDIT = SCRIPTS / "fullcmp_audit.py"
    REPS = SCRIPTS / "fullcmp_reps.py"
    PREFLIGHT = SCRIPTS / "fullcmp_preflight.py"
    QUIET = SCRIPTS / "fullcmp_quiet.py"
    PROFILE_SCRIPT = SCRIPTS / "fullcmp_profile.py"
    HARNESS_COMMIT = (Path(root) / ".snapshot_commit").read_text().strip()
    HARNESS_TREE = snapshot_tree(Path(root))


# Explicit files only: collecting all of tests/unit fails on unrelated modules missing from the venv.
QUICK_TEST_FILES = (
    "tests/unit/test_fullcmp_*.py",
    "tests/unit/test_tfbench_*.py",
    "tests/unit/test_bench_snapshot.py",
    "tests/unit/test_observe_mode.py",
)


def quick_test_paths(root: Path) -> list[str]:
    """The files pre_submit_checks collects (absolute, under root), each pattern expanded, sorted."""
    out: list[str] = []
    for pat in QUICK_TEST_FILES:
        out += sorted(str(p) for p in Path(root).glob(pat))
    return out


def pre_submit_checks(root: Path, repo: Path = REPO_ROOT) -> str:
    """Before any job is written or submitted. (1) The snapshot still equals HEAD (verify_snapshot).
    (2) The static undefined-name check runs on the snapshot: that is what the jobs import.
    (3) The fullcmp_quick subset runs in the live worktree at the same HEAD, which is clean (the
    snapshot refuses a dirty tree), so the tests exercise the code the snapshot contains. The
    snapshot has no .git and lacks data files the tests read, so the subset cannot run there.
    Returns '' when all pass, else the failure."""
    try:
        verify_snapshot(Path(root), repo)
    except HarnessDirty as exc:
        return f"snapshot integrity: {exc}"
    if os.environ.get("TFB_PRESUBMIT_ACTIVE") == "1":
        # a pre-submit's own pytest reached here (through a driver test): refuse, never recurse
        return "nested pre-submit refused (TFB_PRESUBMIT_ACTIVE=1)"
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        TFB_PRESUBMIT_ACTIVE="1",
        TFB_PRESUBMIT_SKIP="1",
    )
    static = [
        HARNESS_PY,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        str(Path(root) / "tests" / "unit" / "test_fullcmp_static.py"),
    ]
    quick = [
        HARNESS_PY,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "-m",
        "fullcmp_quick",
        *quick_test_paths(Path(repo)),
    ]
    for cmd, cwd, env_ in (
        (static, Path(root), dict(env, PYTHONPATH=str(Path(root) / "python"))),
        (quick, Path(repo), dict(env, PYTHONPATH=str(Path(repo) / "python"))),
    ):
        res = subprocess.run(
            cmd, cwd=str(cwd), env=env_, capture_output=True, text=True
        )
        if res.returncode != 0:
            return f"{' '.join(cmd[-3:])} rc={res.returncode}\n{res.stdout[-2000:]}{res.stderr[-1000:]}"
    return ""


def configure(raw_root: Path | None = None, work_dir: Path | None = None) -> None:
    """Point the driver at a separate raw root and work dir (smoke runs). Defaults are the
    production paths; a smoke run must never touch RAW_ROOT or the batch audit manifests."""
    global \
        RAW_ROOT, \
        HOME_ROOT, \
        AUDIT_DIR, \
        QUIET_DIR, \
        PREFLIGHT_DIR, \
        WRAP_ROOT, \
        TFOUT_ROOT
    if raw_root is not None:
        RAW_ROOT = Path(raw_root)
    if work_dir is not None:
        work = Path(work_dir)
        HOME_ROOT = work / "home"
        AUDIT_DIR = work / "audit"
        QUIET_DIR = work / "quiet"
        PREFLIGHT_DIR = work / "preflight"
        WRAP_ROOT = work / "wrap"
        TFOUT_ROOT = work / "tfout"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--batch", required=True, choices=BATCH_CHOICES)
    ap.add_argument(
        "--wiring-only",
        action="store_true",
        help="wiring check only (engine starts, engaged-mode line shows): bypass the quiet-machine gates; every cell record carries "
        "wiring_only=true, the audit and the results store reject it. Needs --raw-root (never the production raw root)",
    )
    ap.add_argument(
        "--direction-only",
        action="store_true",
        help="direction run: the quiet gate runs and RECORDS (attributed holders, contended verdict) instead of refusing; every cell "
        "record carries direction_only=true, the audit and the results store reject it (it ranks, it never publishes). "
        "Needs --raw-root (never the production raw root); not with --wiring-only",
    )
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--engines", default="", help="comma list of manifest engine ids")
    ap.add_argument(
        "--resume-reps",
        action="store_true",
        help="the batch's reps 1-2 are already in the raw root (a driver that died during rep 3): skip "
        "them and run the audit, the rep-3 selection and the rep-3 jobs still missing",
    )
    ap.add_argument(
        "--cells",
        default="",
        help="regex on manifest cell ids: run only the matching cells of the batch (a targeted re-run "
        "after a harness fix; results overwrite the same raw-root files)",
    )
    ap.add_argument(
        "--rep", type=int, default=None, help="run only this rep index (0-based)"
    )
    ap.add_argument(
        "--dry-run", action="store_true", help="print every job; touch no GPU, no queue"
    )
    ap.add_argument("--phase", choices=("preflight", "run"), default="run")
    ap.add_argument(
        "--priority",
        default=None,
        help="gpuq priority of every job of this batch (default 1); a background re-run uses -1 so refactor gates keep the GPU",
    )
    ap.add_argument(
        "--self-check",
        action="store_true",
        help="no GPU, no queue: run gpuq's preflight on every job's submit argv and job body",
    )
    ap.add_argument(
        "--allow-foreign",
        action="store_true",
        help="submit even with a non-fullcmp GPU job",
    )
    ap.add_argument(
        "--profile-rep",
        action="store_true",
        help="also queue one layer-2 profile job per cell group (label ...-prof; excluded from tables)",
    )
    ap.add_argument(
        "--profile-engines",
        default="",
        help="with --profile-rep: only these engines (comma list) get -prof jobs and are required to "
        "have profile rows (default: every engine)",
    )
    ap.add_argument(
        "--profile-only",
        action="store_true",
        help="with --profile-rep and --profile-engines: schedule ONLY the -prof jobs (no timed jobs, no audit, no rep-3 "
        "or quiet requeue); the profile rows land under <raw root>/profile/ beside a finished timed batch",
    )
    ap.add_argument(
        "--snapshot-dir",
        type=Path,
        default=None,
        help="reuse this frozen harness snapshot (harness-<commit>/, verified against git) instead of snapshotting HEAD: "
        "a profile batch runs from the timed batch's own snapshot",
    )
    ap.add_argument(
        "--raw-root",
        type=Path,
        default=None,
        help="raw results root (default: the production root; smoke runs use their own)",
    )
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="work dir for homes, audit manifests, quiet and preflight logs (default: production)",
    )
    ap.add_argument(
        "--inline",
        action="store_true",
        help="run every planned job's command in this process instead of gpuq submit (this process must itself be "
        "one gpuq job: yunshu-verify compare)",
    )
    ap.add_argument(
        "--log-usage-sample",
        action="store_true",
        help="every cell also passes tfbench --log-usage-sample (the first raw usage chunk lands in the session header)",
    )
    ap.add_argument(
        "--yunshu-commit", help="commit to compare (defaults to the recorded pin)"
    )
    a = ap.parse_args(argv)
    # Reject invalid invocation options before reading installation pins or creating
    # checkouts. The release runner has neither, and these errors need neither.
    global PRIORITY
    if a.priority is not None:
        int(a.priority)
        PRIORITY = str(a.priority)
    if a.wiring_only and a.raw_root is None:
        print(
            "refusing: --wiring-only needs its own --raw-root (never the production raw root)",
            file=sys.stderr,
        )
        return 2
    if a.direction_only and (a.raw_root is None or a.wiring_only):
        print(
            "refusing: --direction-only needs its own --raw-root (never the production raw root) and excludes --wiring-only",
            file=sys.stderr,
        )
        return 2
    try:
        requested = (
            fc.resolve_commit(REPO_ROOT, a.yunshu_commit) if a.yunshu_commit else None
        )
        pin = json.loads(PIN_PATH.read_text())
        pin["sha"] = requested or fc.resolve_commit(REPO_ROOT, pin["sha"])
        # Audit metadata includes both preview pins even when the batch selects only one engine.
        for engine in OWN_PIN_ENGINES:
            preview = json.loads(fp.pin_path_for(engine).read_text())
            fc.resolve_commit(REPO_ROOT, preview["sha"])
    except fc.UnknownCommitError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    output = a.work_dir or a.raw_root or host.FULLCMP_ROOT
    with checkout_run(pin, output) as bound:
        if a.yunshu_commit:
            tree = Path(bound["worktree"])
            with (tree / "pyproject.toml").open("rb") as project:
                bound["version"] = tomllib.load(project)["project"]["version"]
            bound["uv_lock_sha256"] = hashlib.sha256(
                (tree / "uv.lock").read_bytes()
            ).hexdigest()
            Path(bound["_pin_path"]).write_text(json.dumps(bound))
        return _run_main(a, bound)


def _run_main(a, pin) -> int:
    try:
        refuse_real_queue(gpuq_env())
    except RealQueueRefused as exc:
        print(str(exc), file=sys.stderr)
        return 2
    global LOG_USAGE_SAMPLE, INLINE
    LOG_USAGE_SAMPLE = a.log_usage_sample
    INLINE = a.inline
    global WIRING_ONLY, DIRECTION_ONLY
    WIRING_ONLY = bool(a.wiring_only)
    DIRECTION_ONLY = bool(a.direction_only)
    configure(a.raw_root, a.work_dir)
    # Every job of this invocation runs from one frozen snapshot of the harness at HEAD, never the
    # live worktree (2026-11-04: a harness edit landed mid-batch and a NameError killed a job).
    test_run = (
        os.environ.get("TFB_PRESUBMIT_SKIP") == "1"
        or os.environ.get("TFB_PRESUBMIT_ACTIVE") == "1"
    )
    if test_run:
        # a unit-test run calls main() on the live tree: no git reads, no snapshot (the snapshot
        # code is tested by test_fullcmp_snapshot.py)
        snap = REPO_ROOT
        print("harness snapshot skipped (test run)", flush=True)
    else:
        try:
            snap = (
                existing_snapshot(a.snapshot_dir, REPO_ROOT)
                if a.snapshot_dir is not None
                else snapshot_harness(HARNESS_WORK, REPO_ROOT)
            )
        except HarnessDirty as exc:
            print(f"refusing: {exc}", file=sys.stderr)
            return 2
        use_harness(snap)
    if test_run:
        # inside a test run or a pre-submit's own pytest: never a second pre-submit (that recursed)
        print(
            "pre-submit skipped: TFB_PRESUBMIT_SKIP/ACTIVE set (test or nested run)",
            flush=True,
        )
        quick = ""
    else:
        quick = pre_submit_checks(snap, REPO_ROOT)
    if quick:
        print("refusing: pre-submit checks failed on the snapshot:", file=sys.stderr)
        print(quick, file=sys.stderr)
        return 2
    if not test_run:
        print(f"harness snapshot: {snap} (commit {HARNESS_COMMIT})", flush=True)

    rows = load_rows(a.manifest)
    if a.cells:
        rx = re.compile(a.cells)
        rows = [
            r
            for r in rows
            if r.get("batch") != a.batch or rx.search(str(r.get("id", "")))
        ]
        if not any(r.get("batch") == a.batch for r in rows):
            print(
                f"refusing: --cells {a.cells!r} matches no {a.batch} cell",
                file=sys.stderr,
            )
            return 2
    engines = [e for e in a.engines.split(",") if e] or None
    if engines:
        # An unknown id would filter every row out and run nothing: fail closed instead.
        missing = unknown_engines(rows, a.batch, engines)
        if missing:
            print(
                f"refusing: no {a.batch} manifest row for engine id(s) {missing} "
                f"(manifest ids: {sorted({r.get('engine') for r in rows if r.get('batch') == a.batch})})",
                file=sys.stderr,
            )
            return 2
    # Every per-engine table, resolved for every selected engine (fullcmp_engine_tables): a miss
    # refuses here, before any job is written, so dry-run, self-check and submission all stop.
    import fullcmp_engine_tables  # lazy: that module imports this driver's siblings

    misses = fullcmp_engine_tables.check_all(
        engines or sorted({r.get("engine") for r in rows if r.get("batch") == a.batch})
    )
    if misses:
        print(fullcmp_engine_tables.format_misses(misses), file=sys.stderr)
        return 2
    profile_engines = [e for e in a.profile_engines.split(",") if e] or None
    if profile_engines and not a.profile_rep:
        print("refusing: --profile-engines needs --profile-rep", file=sys.stderr)
        return 2
    if a.profile_only and not (a.profile_rep and profile_engines):
        print(
            "refusing: --profile-only needs --profile-rep and --profile-engines",
            file=sys.stderr,
        )
        return 2
    if profile_engines:
        known = {r.get("engine") for r in rows if r.get("batch") == a.batch}
        unknown = sorted(set(profile_engines) - known)
        if unknown:
            print(
                f"refusing: --profile-engines names no {a.batch} row: {unknown}",
                file=sys.stderr,
            )
            return 2
    plan = plan_batch(
        rows,
        a.batch,
        pin,
        engines=engines,
        rep=a.rep,
        profile_rep=a.profile_rep,
        profile_engines=profile_engines,
        profile_only=a.profile_only,
    )
    problems = prompt_corpus_problems(plan.runnable)
    if problems:
        for p in problems:
            print(f"refusing: {p}", file=sys.stderr)
        return 2
    # Provenance before anything is printed, checked or submitted: every selected engine must resolve
    # its version, census release date and binary sha256, and the model its census weight shas.
    prov = fp.dry_run_problems(
        [j.engine for j in plan.jobs],
        fp.load_json(fp.CENSUS_PATH),
        pin,
        MODEL_PATH,
    )
    if prov:
        for p in prov:
            print(f"refusing: provenance: {p}", file=sys.stderr)
        record_refusal(a.batch, "provenance", prov)
        return 2
    import fullcmp_engaged as fe

    pre = evidence_problems(plan.jobs, fe.load_table()) + output_problems(plan.jobs)
    if (
        pre
    ):  # M27-1: what used to fail after the whole run fails here, before any model load
        for p in pre:
            print(f"refusing: preflight: {p}", file=sys.stderr)
        record_refusal(a.batch, "preflight", pre)
        return 2

    if a.dry_run or a.self_check:
        if a.self_check:
            bad = self_check(plan.jobs)
            for label, problems in bad.items():
                for p in problems:
                    print(f"SELF-CHECK {label}: {p}", file=sys.stderr)
            print(
                f"self-check: {len(plan.jobs) - len(bad)}/{len(plan.jobs)} jobs pass gpuq preflight",
                flush=True,
            )
            return 1 if bad else 0
        print("dry-run: no preflight, no queue read, no submission")
        print_plan(plan)
        for job in plan.jobs:  # the corpus each generated job body exports (every cell)
            works = sorted(set(re.findall(r"TFB_WORK=(\S+)", job.script)))
            print(f"  job body {job.label}: TFB_WORK={','.join(works) or 'MISSING'}")
        for (
            job
        ) in plan.jobs:  # the observe state each job body exports (timed 0, -prof 1)
            obs = sorted(set(re.findall(r"TFB_OBSERVE=(\S+)", job.script)))
            print(f"  job body {job.label}: TFB_OBSERVE={','.join(obs) or 'MISSING'}")
        return 0

    if a.phase == "preflight":
        return swap_gate(a.batch)

    if not a.allow_foreign:
        foreign = foreign_jobs(gpuq_status_text())
        if foreign:
            for state, jid in foreign:
                print(f"foreign GPU job {state}: {jid}", file=sys.stderr)
            print(
                "refusing: exclusive GPU rule (use --allow-foreign to override)",
                file=sys.stderr,
            )
            return 2

    if any(j.over_cap for j in plan.jobs):
        print("refusing: a single cell exceeds the 20 min job cap", file=sys.stderr)
        return 2
    # Quiet machine before the batch (each job gates again before its cells).
    QUIET_DIR.mkdir(parents=True, exist_ok=True)
    quiet = (
        {"passed": True, "total_foreign_pct": 0.0, "wiring_only": True}
        if WIRING_ONLY
        else fullcmp_quiet.record_contention(log=QUIET_DIR / f"{a.batch}_batch.jsonl")
        if DIRECTION_ONLY
        else fullcmp_quiet.gate(log=QUIET_DIR / f"{a.batch}_batch.jsonl")
    )
    if DIRECTION_ONLY:
        print(
            f"DIRECTION ONLY: the quiet gate is recorded, not enforced ({'CONTENDED' if quiet['contended'] else 'quiet'}, foreign CPU "
            f"{quiet['total_foreign_pct']:.1f}%; holders: {fullcmp_quiet.describe_holders(quiet)}); "
            "the cells are marked direction_only and are no publishable evidence",
            flush=True,
        )
    if WIRING_ONLY:
        print(
            "WIRING ONLY: the quiet-machine gates are bypassed; the cells are marked wiring_only and are no timing evidence",
            flush=True,
        )
    if not quiet["passed"]:
        print(
            f"refusing: host busy before batch {a.batch}: foreign CPU "
            f"{quiet['total_foreign_pct']:.1f}%; holders: {fullcmp_quiet.describe_holders(quiet)}",
            file=sys.stderr,
        )
        return 2
    if swap_gate(a.batch) != 0:
        print("refusing: swap_stable preflight failed", file=sys.stderr)
        return 2

    if a.cells and not a.resume_reps:
        n = supersede_selected(plan)
        print(
            f"{a.batch}: --cells: {n} existing cell record(s) superseded before the re-run",
            flush=True,
        )
    if a.resume_reps:
        # real-1104 B2 (2026-11-07): the driver died with its Claude Code parent during rep 3; reps 1-2 and the
        # end-of-batch rerun are on disk. Skip them; the rep-3 selection below skips cells that already have rep 3.
        ids, failed = [], []
        print(f"{a.batch}: resume: reps 1-2 taken from {RAW_ROOT}", flush=True)
    else:
        try:
            ids, failed = submit_sequential(plan.jobs, pin, retry_log=RETRY_LOG)
        except RealQueueRefused as exc:
            print(str(exc), file=sys.stderr)
            return 2

    if a.profile_only:
        # the timed record is not touched: no audit, rep-3 or quiet requeue here. The profile rows are audited in place
        # afterwards (fullcmp_audit --profile-root <raw root>/profile --full) once the xctrace rows are appended
        print(
            f"{a.batch}: profile-only batch, {len(ids)} jobs done, {failed} failed",
            flush=True,
        )
        return 1 if failed else 0
    # a failed (non-quiet) cell is rerun once at the end, from this snapshot; what is still incomplete fails the batch
    if a.resume_reps:
        still_incomplete = []
    else:
        try:
            _rerun_ids, still_incomplete = rerun_failed_cells(plan, pin)
        except RealQueueRefused as exc:
            print(str(exc), file=sys.stderr)
            return 2
    failed = still_incomplete
    if DIRECTION_ONLY:
        # a direction run ranks engines: no audit (it refuses direction_only cells), no quiet requeue (nothing was refused for
        # contention) and no rep 3 (one rep by design); a cell that did not finish still fails the run
        print(
            f"{a.batch}: direction run, {len(ids)} jobs done; audit, quiet requeue and rep 3 skipped (cells are direction_only)",
            flush=True,
        )
        return 1 if failed else 0
    batches = audited_batches(a.batch)
    manifest_path = AUDIT_DIR / f"{a.batch}_audit_manifest.json"
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_obj = audit_manifest(
        audit_scope_rows(rows, a.batch, plan),
        batches,
        pin,
        plan.engine_order,
        profile_engines,
    )
    # quiet-flagged cells are rerun in their slot; the second pass catches a cell flagged twice
    for _pass in range(
        0 if a.resume_reps else 2
    ):  # a resume keeps the flags the first driver already acted on
        failed += requeue_quiet_flagged(plan, pin, RAW_ROOT, manifest_obj)
    manifest_path.write_text(json.dumps(manifest_obj, indent=2) + "\n")
    audit_rc = run_audit(RAW_ROOT, manifest_path)

    need = run_reps(RAW_ROOT, manifest_path)
    print(f"rep 3 needed for {len(need)} cells", flush=True)
    rep3_bad = 0
    if need:
        want = set(need)
        subset = [r for r in plan.runnable if (r["engine"], r["id"]) in want]
        if a.resume_reps:  # rep-3 results already on disk are not measured again
            have = [r for r in subset if rep3_present(RAW_ROOT, r)]
            subset = [r for r in subset if r not in have]
            print(
                f"resume: {len(have)} cells already have rep 3; {len(subset)} to run",
                flush=True,
            )
        rep3_jobs = plan_jobs(
            {REP3_INDEX: subset}, plan.engine_order, pin, a.batch, label_suffix="-rep3"
        )
        ids3, rep3_bad = submit_sequential(rep3_jobs, pin, retry_log=RETRY_LOG)
        audit_rc = run_audit(RAW_ROOT, manifest_path) or audit_rc

    if failed or audit_rc or rep3_bad:
        print(
            f"{a.batch}: failed jobs {failed}, audit rc {audit_rc}, rep-3 failures {rep3_bad}",
            file=sys.stderr,
        )
        return 1
    print(f"{a.batch}: {len(ids)} jobs done, audit clean", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
