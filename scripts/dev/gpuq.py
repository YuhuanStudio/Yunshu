"""GPU job queue: independent M5 timing and M3 correctness slots.

Benchmarks on a single Apple GPU are only meaningful when nothing else is on it,
so every GPU job goes through this queue. ``submit`` returns at once; a single
background daemon (started on demand, exits when idle) runs jobs in priority,
then FIFO order, each under a timeout, with output in a log file. Waiting is a
plain local process (``wait``), so whoever submitted can block on completion
without polling anything else.

    gpuq submit [--label L] [--timeout MIN|90m|2h] [--long] [--priority N] [--gate] [--short] [--serving-ok] [--mem-gb G] -- cmd args...
    gpuq wait [--max-seconds N] ID [ID ...]  # exit 0 verified / 1 failed / 2 unfinished / 3 contended perf
    gpuq run [opts] -- cmd ...   # submit + wait (drop-in for the old gpu_run.sh)
    gpuq status                  # queue table (paused / waiting-idle / waiting-mem columns)
    gpuq log ID                  # print a job's log
    gpuq hold --until HH:MM [--reason TEXT]  # start nothing new until then (running jobs go on); `gpuq release` ends it
    gpuq cancel ID               # drop a pending job or stop a running one
    gpuq digest [--label-prefix X] [--since 6h] [--peek]  # jobs finished since the last digest, failures and empty outputs flagged

Serving awareness (optional; frontend/docs/developers/serve-and-develop.mdx): with production server URLs configured
(GPUQ_SERVING_URLS, or $GPUQ_DIR/serving.json) a job starts only after every server has been idle for
IDLE_START seconds, is SIGSTOPped (every process group of its own process tree) the moment a production request appears, and
SIGCONTed after IDLE_RESUME idle seconds. Pause intervals go to the job JSON and to the file named by
$GPUQ_PAUSE_FILE (read them with scripts/dev/gpuq_pause.py). ``--serving-ok`` bypasses the gate (CPU-only
jobs, still subject to priority preemption); ``--mem-gb`` is checked against free memory minus the production reserve. The poller reads only the
request counts from /v1/yunshu/status, never prompts.

Priority preemption (Q01): pending p>=0 jobs can pause a running p<=-1 job when free memory admits both
resident jobs, even without a serving config. Unknown/insufficient memory leaves the running job alone.
Submit-level repeatable ``--out PATH`` declares expected results; ``--expect-complete`` requires a line containing
``complete`` in each output. Wait and digest validate declared and legacy command-level output paths.
Duplicate active labels are refused; submitting never deletes earlier artifacts.

CPU contention (Q02): every job records load averages and the top foreign CPU consumers at start,
periodically and end, excluding its own descendants/process group. --quiet jobs (timing measurements) wait for a
continuous quiet window (default summed foreign CPU <150% for 20s, maximum wait 300s). --cpu-threshold,
--quiet-window and --quiet-max-wait override GPUQ_CPU_THRESHOLD / GPUQ_QUIET_WINDOW_S /
GPUQ_QUIET_MAX_WAIT_S. GPUQ_CPU_SAMPLE_S controls stored periodic samples (default 30s); monitoring polls
at most every 2s. Contention is latched in job.contended and GPUQ_CONTENTION_FILE; done is displayed as
contended, and wait returns 3 for otherwise successful contended perf/quiet jobs (failures still return 1).
Processes with nice >=10 are excluded: run CPU suites/builds with ``nice -n 15 taskpolicy -b ...``.
The priority/fairness winner reserves the GPU while waiting for CPU admission, bounded by the smaller
of its max wait and GPUQ_QUIET_HOLD_MAX_S (daemon environment, default 300s). Status shows hold time/reason.

State lives in $GPUQ_DIR (default ~/.cache/yunshu/gpuq). Jobs keep the
submitter's cwd and environment.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpuq_jobs  # noqa: E402,F401  (tests reach the split modules through gpuq.<module>)
import gpuq_lease  # noqa: E402
import gpuq_overrun  # noqa: E402,F401
import gpuq_policy  # noqa: E402,F401
import gpuq_preflight  # noqa: E402
import gpuq_process  # noqa: E402,F401
import gpuq_views  # noqa: E402,F401
from gpuq_contention import (  # noqa: E402
    CPU_TICK_S,
    ENV,
    MAX_POLL_GAP_S,
    ContentionMonitor,
    QuietGate,
    contention_config,
    flag_sample_time,
    job_lock,
    requires_quiet,
)
from gpuq_digest import output_paths, output_sigs, stale_outputs  # noqa: E402
from gpuq_jobs import (  # noqa: E402
    DEFAULT_MEM_GB,
    SHORT_MIN,
    _archived_recent,
    _cap_priority,
    _jobs,
    _lane_short,
    _long,
    _patch_job,
    _priority_caps,
    _reprioritize,
    _save_job,
    archive_old,
    arg_key,
)
from gpuq_policy import (  # noqa: E402
    PARENT_ENV,
    PARENT_MEM_GB,
    _admit,
    _claim,
    _eff_priority,  # noqa: F401  (tests read it via gpuq)
    _m3_eligible,
    _pick,
    _preempting,
    _release_quiet_hold,
    is_verify_parent,
    waiting_parent,
)
from gpuq_process import (  # noqa: E402
    Pauser,
    _alive,  # noqa: F401  (tests read it via gpuq)
    _draining,
    _footprint_gb,
    _signal_tree,
    _sweep_group,
    job_alive,
    job_owned,
    proc_start,
    start_block,
)
from gpuq_serving import (  # noqa: E402
    ServingGate,
    load_serving_config,
    timing_job,
)
from gpuq_state import (  # noqa: E402
    POLL_S,
    _daemon_running,
    _dlog,
    _read,
    _write,
    clock,
    job_path,
    machine_lock_path,
    other_queue,
    paths,
)
from gpuq_views import (
    remote_running,
    restart_blockers,
    result_summary,
    stats,
    status,
    wait,
)  # noqa: E402

paths.configure()  # the queue directory is read from $GPUQ_DIR on every import (a test reloads this module per directory)

# Every job's temp files (Core ML compiles, pytest, HF, MLX scratch) go to a per-job dir next to the queue, removed when
# the job ends: the default TMPDIR is the system disk, where stale ANE compiles piled up to 480 GB (2026-10-25).
IDLE_EXIT_S = 600


STALL_S = 600  # a job whose log stops growing this long is stopped as "stalled"
# A verification parent (yunshu-verify / yv quality) prints nothing while its capture children run (an hour or more): 12-20 19:14 a
# quality parent died by the 10-minute stall and its 13 children kept running. Its default stall is long; an explicit --stall wins.
PARENT_STALL_S = 3 * 3600


def default_stall_min(cmd: list[str]) -> float:
    return (PARENT_STALL_S if is_verify_parent(cmd) else STALL_S) / 60


WAKE_POLL_S = 0.125  # a power of two, so chunked sleeps sum exactly to POLL_S


def _new_id(label: str) -> str:
    stamp = time.strftime("%m%d-%H%M%S")
    n = 0
    while True:
        jid = f"{stamp}-{n:02d}-{label}"[:80]
        if not (paths.jobs / f"{jid}.json").exists():
            return jid
        n += 1


def _refuse_second_queue() -> None:
    if owner := other_queue():
        raise SystemExit(
            f"gpuq: refused: the queue {owner} runs the jobs of this machine; a second queue would use the same GPU "
            "beside it, unseen. Submit there (unset GPUQ_DIR). Another directory is not a dry run: its jobs really start."
        )


def _ensure_daemon() -> None:
    if _daemon_running():
        return
    _refuse_second_queue()
    log = open(paths.root / "daemon.log", "a")  # noqa: SIM115 - handed to the daemon process
    subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "_daemon"],
        stdout=log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )


_served = {"started": -1e18}


def _keep_served() -> None:
    """Somebody waits for a job and no daemon runs (it was killed, or crashed): start one, at most once a minute. Without it a job the
    old daemon had paused stays stopped, holding its memory, and the wait never ends."""
    if _draining() or _daemon_running() or time.monotonic() - _served["started"] < 60:
        return
    _served["started"] = time.monotonic()
    print("gpuq: no daemon was running: started one", file=sys.stderr, flush=True)
    _ensure_daemon()


def timeout_minutes(value: str) -> float:
    """CLI durations: bare values retain the historical minutes unit."""
    match = re.fullmatch(r"\s*(\d+(?:\.\d*)?|\.\d+)\s*([mh]?)\s*", value)
    if not match:
        raise argparse.ArgumentTypeError("timeout must be positive minutes, 90m or 2h")
    minutes = float(match[1]) * (60 if match[2] == "h" else 1)
    if not math.isfinite(minutes) or minutes <= 0:
        raise argparse.ArgumentTypeError("timeout must be finite and positive")
    return minutes


def check_timeout(minutes: float, long: bool) -> None:
    if not math.isfinite(minutes) or minutes <= 0:
        raise ValueError("timeout must be finite and positive")
    if minutes > 240 and not long:
        raise ValueError(
            f"timeout {minutes:g} minutes = {minutes / 60:g} hours exceeds 240 minutes (4 hours); "
            "use --long to confirm, or specify units such as --timeout 90m / --timeout 2h"
        )


def submit(
    cmd: list[str],
    label: str,
    timeout_min: float,
    priority: int,
    stall_min: float | None = None,
    serving_ok: bool = False,
    mem_gb: float | None = None,
    outputs: list[str] | None = None,
    expect_complete: bool = False,
    quiet: bool = False,
    cpu_config: dict | None = None,
    device: str = "m5",
    gate: bool = False,
    short: bool = False,
    precheck: str | None = None,
    allow_spaced_args: bool = False,
    workload: str | None = None,
    long: bool = False,
) -> str:
    check_timeout(timeout_min, long)
    if (
        not _daemon_running()
    ):  # before the record is written: a refused submit leaves no job behind
        _refuse_second_queue()
    # Refused before anything is queued: a label is one token, and an argv element that is several
    # arguments glued together (zsh does not word-split $VAR) fails in 0 s after its queue wait.
    refusals = gpuq_preflight.label_problems(label)
    if not allow_spaced_args:
        refusals += gpuq_preflight.spaced_arg_problems(cmd, os.getcwd())
    if refusals:
        raise ValueError("refused:\n  - " + "\n  - ".join(refusals))
    if stall_min is None:
        stall_min = default_stall_min(cmd)
    if short:
        timeout_min = min(timeout_min, SHORT_MIN)
    if device not in {"m5", "m3", "any"}:
        raise ValueError("device must be m5, m3 or any")
    if quiet and device != "m5":
        raise ValueError(
            "--quiet requires --device m5; M3 cannot decide M5 performance"
        )
    if mem_gb is None:
        mem_gb = 0.0 if serving_ok else DEFAULT_MEM_GB
    if not math.isfinite(mem_gb) or mem_gb < 0:
        raise ValueError("mem_gb must be finite and nonnegative")
    if is_verify_parent(cmd):
        # a verification parent only waits for its capture children: a few GB, never the children's memory, and it must not wait for an
        # idle production before it can submit them
        serving_ok = True
        if mem_gb > PARENT_MEM_GB:
            print(
                f"gpuq: verification parent declared {PARENT_MEM_GB:g} GB (asked {mem_gb:g}: that is its children's memory)",
                file=sys.stderr,
            )
            mem_gb = PARENT_MEM_GB
    if serving_ok and mem_gb == 0 and device == "m5":
        import gpuq_remote

        named = sorted(p for p in cmd if gpuq_remote.model_sources([p], {})[0])
        if named:
            raise ValueError(
                f"--serving-ok without --mem-gb refused: the command names a checkpoint ({named[0]}); a job beside production must declare "
                "the memory it will use, or nothing checks that it fits"
            )
    if serving_ok and mem_gb > gpuq_jobs.SERVING_OK_MAX_GB:
        raise ValueError(
            f"--serving-ok with --mem-gb {mem_gb:g} refused: a job beside production may declare at most "
            f"{gpuq_jobs.SERVING_OK_MAX_GB:g} GB; a bigger one runs in a lead window without --serving-ok"
        )
    if device != "m5" and mem_gb > 28:
        raise ValueError("M3 admission: maximum 28 GB (36 GB minus 8 GB user reserve)")
    # The laptop takes only its allowlisted checkpoints (gpuq_remote.M3_MODELS). A device=m3
    # job naming any other one is refused here; an `any` job is kept off the laptop lane.
    import gpuq_remote

    tree_conflict = (
        gpuq_remote.verify_tree_conflict(cmd, dict(os.environ))
        if device != "m5"
        else None
    )
    if device == "m3" and tree_conflict:
        raise ValueError("M3: " + tree_conflict)
    m3_refused = (
        gpuq_remote.refused_m3_models(cmd, dict(os.environ)) if device != "m5" else []
    )
    if tree_conflict:
        m3_refused.append(tree_conflict)
    if device != "m5":
        m3_refused += gpuq_remote.m3_input_refusals(cmd, dict(os.environ))
        source_refusals = gpuq_remote.source_tree_refusals(
            cmd, dict(os.environ), os.getcwd()
        )
        if device == "m3" and source_refusals:
            raise ValueError(
                "M3 cannot see the job's sources: " + "; ".join(source_refusals)
            )
        m3_refused += source_refusals
    if device == "m3" and m3_refused:
        raise ValueError(
            f"M3: checkpoints {m3_refused} are not allowed on the laptop; "
            f"allowed: {sorted(gpuq_remote.M3_MODELS)}"
        )
    if device != "m5" and _daemon_running():
        caps = _read(paths.root / "daemon-capabilities.json")
        try:
            lock_pid = (paths.root / "daemon.lock").read_text().strip()
        except OSError:
            lock_pid = ""
        if "m3" not in caps.get("devices", []) or str(caps.get("pid")) != lock_pid:
            raise ValueError(
                "running daemon does not support M3 lanes; use an upgraded isolated GPUQ_DIR (do not restart the live daemon)"
            )
    cfg = contention_config({"contention_config": cpu_config or {}})
    # A job that cannot succeed (syntax error, missing script / model, module not on
    # its PYTHONPATH) is refused now instead of failing after its queue wait.
    if os.environ.get("GPUQ_NO_PREFLIGHT") != "1":
        problems = gpuq_preflight.preflight(
            cmd, os.getcwd(), dict(os.environ), outputs=outputs
        )
        if problems:
            raise ValueError(
                "preflight failed (GPUQ_NO_PREFLIGHT=1 skips it):\n  - "
                + "\n  - ".join(problems)
            )
        for d in gpuq_preflight.ensure_out_dirs(cmd, os.getcwd()):
            print(f"gpuq: created output directory {d}", file=sys.stderr)
    if precheck:
        # CPU-only checks (lint, format, the docs/registry tests) run here, before anything is
        # queued: inside the job they waited behind the GPU queue and failed on a stale tree.
        rc, tail = gpuq_preflight.run_precheck(precheck, os.getcwd())
        if rc:
            behind = gpuq_preflight.behind_main(os.getcwd())
            hint = (
                f"\n  this worktree is {behind} commits behind main: merge main there, then resubmit"
                if behind
                else ""
            )
            raise ValueError(
                f"precheck failed (rc={rc}); nothing was queued:\n{tail}{hint}"
            )
    paths.jobs.mkdir(parents=True, exist_ok=True)
    paths.logs.mkdir(parents=True, exist_ok=True)
    # Serialize label admission and id allocation across all submitters.
    # Memory planning and the learned timeout read job history and need no lock: only the duplicate-label check and
    # id allocation are serialised across submitters (a cold history scan inside submit.lock held every submitter).
    mem_requested = mem_gb
    planned = gpuq_policy._need_gb(
        {
            "label": label,
            "mem_gb": mem_gb,
            "workload": workload,
            "cmd": cmd,
            "cwd": os.getcwd(),
            "outputs": outputs or [],
        }
    )
    if planned > mem_gb:
        print(
            f"gpuq: memory raised to {planned:g} GB at submit (declared {mem_gb:g} GB; measured peaks "
            f"of this workload, capped at the machine budget); status, admission and the overrun watch use {planned:g} GB",
            file=sys.stderr,
        )
        mem_gb = planned
    timeout_s, timeout_note = gpuq_preflight.learned_timeout(
        label, timeout_min * 60, _jobs() + _archived_recent(7), cmd=cmd
    )
    if short and timeout_s > SHORT_MIN * 60:
        timeout_s, timeout_note = SHORT_MIN * 60, "capped at the short-lane limit"
    check_timeout(timeout_s / 60, long)
    print(
        f"gpuq: timeout {timeout_s / 3600:g} hours ({timeout_s / 60:g} minutes; "
        f"requested {timeout_min / 60:g} hours)",
        file=sys.stderr,
    )
    if timeout_note:
        print(f"gpuq: timeout {timeout_note}", file=sys.stderr)
    with open(paths.root / "submit.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # the duplicate check must see every submit that finished before we got the lock, not a cache built earlier
        gpuq_jobs._JOBS_CACHE["t"] = gpuq_jobs._JOBS_CACHE["t_full"] = 0.0
        if any(
            j.get("label") == label and j.get("state") in ("pending", "running")
            for j in _jobs()
        ):
            raise ValueError(f"duplicate active label: {label}")
        jid = _new_id(label)
        _write(
            paths.jobs / f"{jid}.json",
            {
                "id": jid,
                "device": device,
                "requested_device": device,
                "m3_refused": m3_refused,
                "remote_host": None,
                "rc": None,
                "pid": None,
                "label": label,
                "cmd": cmd,
                "cwd": os.getcwd(),
                "env": _job_env(os.environ),
                "timeout_s": timeout_s,
                "timeout_note": timeout_note,
                "stall_s": stall_min * 60,
                "priority": priority,
                "gate": bool(gate),
                "short": bool(short),
                "serving_ok": serving_ok,
                "mem_gb": mem_gb,
                "mem_requested_gb": mem_requested,
                "workload": workload,
                "outputs": [
                    str(Path(p).expanduser().resolve()) for p in (outputs or [])
                ],
                "expect_complete": expect_complete,
                "quiet": quiet,
                "contention_config": cfg,
                "contended": False,
                "submitted": clock.now(),
                "state": "pending",
            },
        )
    _ensure_daemon()
    _poke_daemon()
    return jid


def _read_rc(jid: str) -> int | None:
    try:
        return int((paths.logs / f"{jid}.rc").read_text().strip())
    except (OSError, ValueError):
        return None


# What a job may inherit. Job files are plain JSON on a shared disk, so the submitter's environment is not copied
# whole: only these names, and the families our jobs and probes are steered with.
_ENV_NAMES = frozenset(
    [
        "PATH",
        "HOME",
        "TMPDIR",
        "USER",
        "LOGNAME",
        "SHELL",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TERM",
        "TZ",
        "VIRTUAL_ENV",
        "SDKROOT",
        "DEVELOPER_DIR",
        "CI",
        "CI_LOCAL",
        "GITHUB_ACTIONS",
        "NO_PROXY",
        "DYLD_INSERT_LIBRARIES",
        "TRANSFORMERS_OFFLINE",
        "TOKENIZERS_PARALLELISM",
        "OMP_NUM_THREADS",
        "PROBE_CHAIN_DEPTH",
        "SAMPLE_OUT",
        "FT_MORE",
        "SNAP_DIR",
        "VENDOR_SCAN_DIR",
        "REPLAY_HOME",
        "DIE_AT_START",
        "AGX_RELAX_CDM_CTXSTORE_TIMEOUT",
        "ZEROADAPT_REPRO_GPU",
        "ISOLATION_MODES",
        "PREFILL_CENSUS_FLAG",
        "PHASE_MARK",
        "M3_KEY",
        "SSH_AUTH_SOCK",
    ]  # paths to a key and to the agent socket, not secrets
)
_ENV_FAMILIES = (
    "AGENTBENCH_", "AGENTCOMPAT_", "AGENTIC_", "APC_", "CAPTURE_", "CENSUS_", "COVAUDIT_", "CSPEC_", "DECOMP_",
    "DOC_LIVE_", "EGEMMA2_", "FN80_", "FNPREFILL_", "FT_", "GAPTABLE_", "GENCMP_", "GPUQ_", "HF_", "HP_", "HWV_",
    "ICON_", "KLD_", "M3RUN_", "M3_", "MEMG10_", "METAL_", "METALBUF_", "MLX_", "MMLU_", "MTL_", "MXPEAK_",
    "PAIRED_", "PB2_", "PLAYWRIGHT_", "PROBE_", "PYTEST_", "PYTHON", "QG_", "QH_", "QWEN_", "REFSYNC_", "S34_",
    "S48_", "SEARCHRANK_", "SHORTDECODE_", "SIGNAL_SENTINEL_", "STEPCAP_", "STREAM_AB_", "SVC_", "TFB_",
    "TOOL_SILENCE_", "TRACE_", "TTFT_PROBE_", "UV_", "VERIFY_", "YUNSHU_", "YVP_", "YV_",
)  # fmt: skip
_ENV_SECRET = re.compile(
    r"(TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIALS?|COOKIE|_KEY|APIKEY|_AUTH|_HEADERS)$"
)


def _job_env(environ) -> dict:
    """The names of the submitter's environment a job may inherit. A name that reads as a credential is dropped even
    inside an allowed family. ``GPUQ_ENV_PASS=NAME,NAME`` carries further names, which is a choice made at submit."""
    asked = {
        n.strip() for n in environ.get("GPUQ_ENV_PASS", "").split(",") if n.strip()
    }
    return {
        k: v
        for k, v in environ.items()
        if k in asked
        or k in _ENV_NAMES
        or (k.startswith(_ENV_FAMILIES) and not _ENV_SECRET.search(k))
    }


MEM_RESERVE_S = float(os.environ.get("GPUQ_MEM_RESERVE_S", 30 * 60))


MAX_REQUEUES = int(os.environ.get("GPUQ_MAX_REQUEUES", 3))


PEAK_SAMPLE_S = 5.0


_PEAK_T: dict[str, float] = {}


def _sample_peak(job: dict, path: Path, pid: int | None, now: float) -> None:
    """Record the job's peak process-tree footprint (``peak_gb``) every PEAK_SAMPLE_S; stamp a declaration
    overrun and, while the host swaps, pause / flag a job far over its declaration (gpuq_overrun)."""
    if not pid or now - _PEAK_T.get(job["id"], 0.0) < PEAK_SAMPLE_S:
        return
    _PEAK_T[job["id"]] = now
    gb = _footprint_gb(pid)
    if gb is not None and gb > job.get("peak_gb", 0.0) + 0.5:
        job["peak_gb"] = round(gb, 1)
        _patch_job(path, peak_gb=job["peak_gb"])
    try:
        gpuq_overrun.watch(job, lambda **kw: _patch_job(path, **kw), gb, now)
    except Exception as exc:  # noqa: BLE001  (a watcher bug must never stop a job)
        print(f"gpuq: overrun watch failed: {exc}", file=sys.stderr)


# What a job IS, as opposed to what happened to it: a requeued copy carries all of it. Every key ``submit`` writes is in one of these two
# (tests/unit/test_gpuq_job_record.py), so a new option cannot be lost silently (gate, short, workload and the request were: Q9).
JOB_SPEC = [
    "device",
    "requested_device",
    "m3_refused",
    "label",
    "cmd",
    "cwd",
    "env",
    "timeout_s",
    "timeout_note",
    "stall_s",
    "priority",
    "priority_requested",
    "own_priority",
    "gate",
    "short",
    "serving_ok",
    "mem_gb",
    "mem_requested_gb",
    "workload",
    "outputs",
    "expect_complete",
    "quiet",
    "contention_config",
]
RUN_STATE = ["id", "remote_host", "rc", "pid", "contended", "submitted", "state"]


def _requeue(
    job: dict, path: Path, reason: str = "memory for p>=0 work", **changed
) -> str:
    """Stop a backlog job (through the cancel path) and queue a fresh copy of it, with the fields that are to differ."""
    raw = _read(path)
    clone = {k: raw[k] for k in JOB_SPEC if k in raw}
    cmd = list(clone.get("cmd") or [])
    if (
        gpuq_preflight.program(cmd) == "yunshu_verify session"
        and "--skip-done" not in cmd
    ):
        clone["cmd"] = [
            *cmd,
            "--skip-done",
        ]  # the copy skips the cells the stopped run already recorded: a 20-38 min session restarted from zero
    jid = _new_id(raw.get("label") or "requeued")
    clone.update(
        id=jid,
        remote_host=None,
        rc=None,
        pid=None,
        contended=False,
        submitted=raw.get("submitted", clock.now()),
        state="pending",
        requeue_of=raw["id"],
        requeues=raw.get("requeues", 0) + 1,
        **changed,
    )
    _write(paths.jobs / f"{jid}.json", clone)
    note = dict(requeued_as=jid, cancel_reason=reason)
    job.update(note)
    _patch_job(path, cancel=True, **note)
    return jid


def _priority_step(pauser: Pauser, gate: ServingGate, now: float) -> bool:
    """Run admitted p>=0 work inside a p<=-1 pause; reclaim memory only by requeueing.

    Returns True while priority work still owns the pause. The nested runner
    cannot preempt again (its priority is >=0), so at most two jobs are resident.
    """
    if gate.busy:
        return False  # resident requests outrank every research priority
    yielding = False
    all_jobs: list[dict] = []
    if pauser.job.get("priority", 0) >= 0:
        # only backlog (raw p<=-1) work, or a verification parent that only waits for its children, is ever paused for priority
        if not is_verify_parent(pauser.job.get("cmd") or []):
            return False
        all_jobs = [j for j in _jobs() if j.get("device", "m5") in {"m5", "any"}]
        yielding = waiting_parent(pauser.job, all_jobs)
        if not yielding:
            return False
    if pauser.job.get("interleaved"):
        # An interleaved short job was started instead of the waiting long job and
        # is bounded by the short timeout: pausing it for that same job would leave
        # the GPU idle with the short job resident and the long job not yet admitted.
        return False
    if pauser.job.get("requeued_as"):
        return False  # being stopped for a requeue: the cancel path finishes it
    if start_block():
        return False  # a restart is waiting or the operator holds the queue: start nothing new
    jobs = all_jobs or [j for j in _jobs() if j.get("device", "m5") in {"m5", "any"}]
    yielding = yielding or waiting_parent(pauser.job, jobs)
    if pauser.job.get("window_group") is not None and not yielding:
        # The window chose this job over the pending ones (its list, or the backlog's turn): it is not stopped for them while production
        # is off. One unanswered question to the server is not the end of the window.
        if gate.production_off(now):
            pauser.window_seen = now
        if now - getattr(pauser, "window_seen", float("-inf")) < 60:
            return False
    pending = _preempting(jobs, jobs)
    high = _admit(jobs, gate, preempt=True)
    # A p>=0 job does not fit in memory. A stopped backlog job is resident but makes
    # no progress, and research labels (capped in priority_caps.json) never hold
    # core work back: stop the backlog job and queue a fresh copy of it (at most
    # MAX_REQUEUES times; after that the reservation below lets it finish). Other
    # running backlog work keeps running and the p>=0 job waits for it.
    research = "priority_cap" in _cap_priority(dict(pauser.job), _priority_caps())
    if (
        any(j.get("waiting") == "mem" for j in pending)
        and (pauser.paused or research)
        and not yielding  # a waiting parent is paused, never stopped: stopping it would cancel its children
        and pauser.job.get("requeues", 0) < MAX_REQUEUES
    ):
        _requeue(pauser.job, pauser.path)
        return False
    # Head-of-line memory reservation. Preemption keeps the paused job resident,
    # so a large p>=0 job is memory-blocked for as long as smaller jobs keep
    # preempting in its place. Once it has waited MEM_RESERVE_S, stop preempting:
    # the backlog job resumes, finishes and frees its memory, and the large job
    # gets the slot through ordinary admission.
    if any(
        j.get("waiting") == "mem" and now - j.get("submitted", now) >= MEM_RESERVE_S
        for j in pending
    ):
        return False
    # Memory admission decides whether to pause. The serving start window only
    # decides when the admitted high-priority job can start; it must not let the
    # low-priority job resume early through the shorter serving resume window.
    if any(j.get("waiting") != "mem" for j in pending):
        # A stopped job stays resident. Behind a long job (a suite cell, a soak) that is
        # memory and swap for its whole run, and a cancel is only seen once the nested
        # run returns (2026-10-20: a stopped Flash-Next job sat under a 60-minute 27B
        # soak, which swapped 15 GB). Only short work may run over a stopped job.
        long_preemptor = any(_long(j) for j in pending if j.get("waiting") != "mem")
        if (
            (requires_quiet(pauser.job) and not pauser.paused or long_preemptor)
            and not yielding
            and pauser.job.get("requeues", 0) < MAX_REQUEUES
        ):
            # A timing job measures wall time: once stopped, its numbers are void, and
            # its resident server plus the priority job overcommit memory and swap
            # (two 27B replykv timing runs swapped 1.4-2 GB under gate jobs). Stop it
            # and queue a fresh copy instead of pausing it.
            _requeue(pauser.job, pauser.path)
            return False
        pauser.pause(now, reason="priority")
    if high is not None:
        path = paths.jobs / f"{high['id']}.json"
        if _claim(high, "m5"):
            _execute(high, path, gate)
        return True
    return (
        bool(pending) and pauser.paused and pauser.job.get("pause_reason") == "priority"
    )


def _back_in_queue(job: dict, path: Path, why: str) -> None:
    """A job the server did not grant after all: as if it had not been chosen. Nothing of it has run."""
    if why == "refused":  # it can never be granted, and its record says so
        return
    for name in ("lease_id", "granting", "pid", "pid_start", "started", "starting"):
        job.pop(name, None)
    job.update(state="pending", waiting=why)
    _save_job(path, job)


def _run_one(job: dict, path: Path, gate: ServingGate | None = None) -> None:
    gate = gate or ServingGate()
    ledger = gpuq_lease.ledger_of(gate)
    _release_quiet_hold(job, clock.now())
    job.update(
        state="running", started=clock.now(), pid=None, pid_start=None, starting=True
    )
    job["out_before"] = _output_snapshot(job)
    job["out_start"] = output_sigs(job)
    # A cancel can arrive while the outputs are inspected, before a process
    # exists. Do not launch work already cancelled (nor wait for its SIGINT).
    if _read(path).get("cancel"):
        job.update(state="cancelled", ended=clock.now(), starting=False, rc=None)
        if ledger is not None:
            gpuq_lease.give_back(ledger, job)
        _save_job(path, job)
        return
    log = open(paths.logs / f"{job['id']}.log", "w")  # noqa: SIM115 - closed after the job ends
    pause_file = paths.logs / f"{job['id']}.pauses.json"
    _write(pause_file, {"pauses": []})
    monitor = ContentionMonitor(job, path, paths.logs, _write, _read)
    monitor.record("start")
    try:
        rc_file = paths.logs / f"{job['id']}.rc"
        job_tmp = paths.tmps / job["id"]
        job_tmp.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(
            [
                "/bin/sh",
                "-c",
                (gpuq_lease.STOP_FIRST if ledger else "")
                + '"$@"; rc=$?; echo $rc > "$GPUQ_RC"; exit $rc',
                "sh",
                *job["cmd"],
            ],
            cwd=job["cwd"],
            env={
                **job["env"],
                **{ENV[k]: str(v) for k, v in monitor.cfg.items()},
                "GPUQ_DEVICE": "m5",
                "GPUQ_JOB_ID": str(job["id"]),
                "GPUQ_RC": str(rc_file),
                "GPUQ_PAUSE_FILE": str(pause_file),
                "GPUQ_CONTENTION_FILE": str(monitor.flag),
                "TMPDIR": str(job_tmp),
            },
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as e:
        log.write(f"gpuq: failed to start: {e}\n")
        job.update(state="failed", rc=127, ended=clock.now(), starting=False)
        monitor.record("end")
        log.write(monitor.summary() + "\n")
        _save_job(path, job)
        log.close()
        return
    job.update(pid=proc.pid, pid_start=proc_start(proc.pid), starting=False)
    job["pauses"] = []
    job["waiting"] = None
    _save_job(path, job)
    if ledger is not None:
        need = gpuq_policy._admit_gb(job, gate.reserve_gb)
        why = gpuq_lease.start(ledger, job, path, proc.pid, need)
        if why is not None:
            proc.wait()
            log.close()
            shutil.rmtree(job_tmp, ignore_errors=True)
            _back_in_queue(job, path, why)
            return
        job["started"] = clock.now()
    pauser = gpuq_lease.pauser_for(job, path, gate)
    serving_ok = gpuq_jobs.serving_ok(job)
    rc, why = None, None
    last_size, last_growth = -1, clock.now()
    while rc is None:
        try:
            rc = proc.wait(
                timeout=min(POLL_S, CPU_TICK_S, gate.poll_s)
                if gate.enabled
                else min(POLL_S, CPU_TICK_S)
            )
        except subprocess.TimeoutExpired:
            now = clock.now()
            if job.get("pid_start") is None:
                _note_start(job, path, proc.pid)
            if gate.enabled:
                gate.poll(now)
            cancelled = bool(_read(path).get("cancel"))
            if cancelled:
                pauser.resume(now)  # a stopped group cannot act on SIGINT
            elif not _priority_step(pauser, gate, now):
                pauser.step(gate, serving_ok, now)
                _requeue_ended(pauser)
            now = clock.now()
            monitor.poll(now)
            gpuq_lease.contended(job, pauser, monitor)
            _sample_peak(job, path, proc.pid, now)
            if pauser.paused:
                continue  # timeouts and stall detection only count active time
            deadline = job["started"] + job["timeout_s"] + pauser.total(now)
            log_path = paths.logs / f"{job['id']}.log"
            size = log_path.stat().st_size if log_path.exists() else 0
            if size != last_size:
                last_size, last_growth = size, now - pauser.total(now)
            if cancelled:
                why = "cancelled"
            elif now > deadline:
                why = "timeout"
            elif _stalled(job, now - pauser.total(now) - last_growth):
                why = "stalled"
                log.write(_stall_note(job) + "\n")
                log.flush()
            if why:
                if why == "timeout" and _lane_short(job):
                    log.write(
                        f"\ngpuq: short-lane job exceeded its {job['timeout_s'] / 60:g} min "
                        "timeout and was killed (declare an honest --timeout; >"
                        f"{SHORT_MIN:g} min jobs are not short)\n"
                    )
                    log.flush()
                os.killpg(proc.pid, signal.SIGINT)
                try:
                    rc = proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    _signal_tree(proc.pid, signal.SIGKILL)
                    rc = proc.wait()
    # The command's own exit status is in the rc file; the shell's status alone is not
    # trusted (a wrapper that ends in `echo` exits 0 after a crash).
    shutil.rmtree(paths.tmps / job["id"], ignore_errors=True)
    rc_file_rc = _read_rc(job["id"])
    if rc_file_rc is not None:
        rc = rc_file_rc
    elif not why:
        rc = rc if rc not in (None, 0) else None  # no rc file: unknown, not success
    if rc != 0 and _server_ended(pauser):
        why = "cancelled"
    if ledger is not None:
        gpuq_lease.give_back(ledger, job)
    state = why or ("done" if rc == 0 else "failed")
    ended = clock.now()
    if pauser.paused:  # the job died while stopped: close the interval
        pauser.pauses[-1][1] = ended
        pauser.job["pauses"], pauser.job["paused"] = pauser.pauses, False
    job.update(state=state, rc=rc, ended=ended, paused=False, pause_reason=None)
    gpuq_overrun.stamp(
        job, lambda **kw: None
    )  # final peak vs declaration (persisted with the job below)
    reaped = sorted(
        set(gpuq_preflight.reap(str(rc_file))) | set(_sweep_group(proc.pid))
    )
    if reaped:
        job["reaped_pids"] = reaped
        log.write(f"\ngpuq: reaped {len(reaped)} leftover process(es): {reaped}")
    log.write(
        f"\ngpuq: {state} rc={rc} after {ended - job['started']:.0f}s "
        f"({len(pauser.pauses)} pauses, {pauser.total(ended):.0f}s paused)\n"
    )
    if gpuq_preflight.nothing_ran(list(job.get("cmd") or []), rc):
        log.write(
            f"gpuq: NOTHING RAN (pytest exit {rc}): this is a failure, not a pass\n"
        )
    monitor.record("end", ended)
    log.write(monitor.summary() + "\n")
    log.close()
    _write(paths.logs / f"{job['id']}.pauses.json", {"pauses": pauser.pauses})
    job["summary"] = result_summary(paths.logs / f"{job['id']}.log")
    job["stale_outputs"] = stale_outputs(job)
    _save_job(path, job)
    _stamp_local_outputs(job)


SERVER_ENDS_SAID = (
    3  # a job ended for requests this often is not getting anywhere: say so
)


def _requeue_ended(pauser: Pauser) -> None:
    """The server takes the job's memory for a request: a fresh copy waits for its turn, this one ends."""
    why = getattr(pauser, "ended", None)
    if why and not pauser.job.get("requeued_as"):
        times = int(pauser.job.get("server_ends") or 0) + 1
        if times >= SERVER_ENDS_SAID:
            why += (
                f", {times} times now: it needs a time without requests, or less memory"
            )
            print(f"gpuq: {pauser.job['id']} was ended because {why}", file=sys.stderr)
        again: dict = {"server_ends": times}
        # the copy asks for what the job took, from its first line on: a dispatcher may read it at once
        need = getattr(pauser, "peak_gb", 0.0) * gpuq_overrun.OVERRUN_MARGIN
        if need > gpuq_overrun.declared_of(pauser.job) * gpuq_overrun.OVERRUN_MARGIN:
            again["mem_gb"] = again["mem_requested_gb"] = round(need, 1)
        _requeue(pauser.job, pauser.path, why, **again)


def _server_ended(pauser: Pauser) -> bool:
    if not isinstance(pauser, gpuq_lease.LeasePauser) or not pauser.revoked():
        return False
    pauser.ended = pauser.ended or "its memory was needed"
    if not _read(pauser.path).get("cancel"):
        _requeue_ended(pauser)
    return True


def _note_start(job: dict, path: Path, pid: int) -> None:
    """The start time of our own running child could not be read at launch: without it the job cannot be paused. Read it again."""
    start = proc_start(pid)
    if not job.get("start_unread"):
        job["start_unread"] = True
        _dlog("process start time unread at launch", job=job["id"], pid=pid)
    if start is not None:
        job["pid_start"] = start
        _patch_job(path, pid_start=start)


def _output_snapshot(job):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
    from device_evidence import snapshot_outputs

    return snapshot_outputs(output_paths(job))


def _stamp_local_outputs(job):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
    from device_evidence import stamp_output

    before = job.get("out_before", {})
    for output in output_paths(job):
        stamp_output(output, "m5", before=before, job_id=job.get("id"))


def _run_remote(job: dict, path: Path) -> None:
    import gpuq_remote

    job.update(
        state="running", started=clock.now(), pid=None, pauses=[], contended=False
    )
    job["out_start"] = output_sigs(job)
    _save_job(path, job)
    with open(paths.logs / f"{job['id']}.log", "w", buffering=1) as log:
        remote = gpuq_remote.Remote(
            job, path, SimpleNamespace(paths=paths, _write=_write, _read=_read), log
        )
        try:
            remote.run()
            state = remote.reason or ("done" if job.get("rc") == 0 else "failed")
        except Exception as exc:
            state = remote.reason or "failed"
            job.update(error=str(exc))
            log.write(f"gpuq M3: {exc}\n")
        try:
            remote.cleanup()
        except Exception as exc:
            log.write(f"gpuq M3 cleanup: {exc}\n")
        if job.get("rc") is not None:
            (paths.logs / f"{job['id']}.rc").write_text(str(job["rc"]))
        job.update(state=state, ended=clock.now(), pid=None)
        log.write(f"gpuq: device=m3 {state} rc={job.get('rc')}\n")
    job["stale_outputs"] = stale_outputs(job)
    _save_job(path, job)
    _write(paths.logs / f"{job['id']}.pauses.json", {"pauses": []})


def _adopt_remote(job: dict, path: Path, gate=None) -> None:
    # A lost transport never becomes success; stop the remote group before reuse.
    import gpuq_remote

    with open(paths.logs / f"{job['id']}.log", "a") as log:
        remote = gpuq_remote.Remote(
            job, path, SimpleNamespace(paths=paths, _write=_write, _read=_read), log
        )
        try:
            remote.stop()
        except Exception as exc:
            _write(
                paths.root / "m3-quarantine.json", {"error": str(exc), "job": job["id"]}
            )
        try:
            remote.collect()
            remote.cleanup()
        except Exception as exc:
            log.write(f"gpuq M3 recovery: {exc}\n")
    job.update(
        state="lost",
        rc=None,
        pid=None,
        ended=clock.now(),
        adopted=True,
        error="M3 transport interrupted; not completion evidence",
    )
    _save_job(path, job)


def _stalled(job: dict, quiet_s: float) -> bool:
    """True when the job's log has not grown for its stall limit (stall_s <= 0 disables)."""
    limit = job.get("stall_s", STALL_S)
    return bool(limit) and limit > 0 and quiet_s > limit


def _stall_note(job: dict) -> str:
    return f"\ngpuq: stalled: no output for {job.get('stall_s', STALL_S) / 60:g} min"


def _adopt_unstarted(job: dict, path: Path) -> None:
    """A running record without a pid: the daemon died while it was starting the job. The command may run already, so whatever
    carries this job's GPUQ_RC in its environment is ended (only for a record of this version; else it is named); the job is lost."""
    rc_file = str(paths.logs / f"{job['id']}.rc")
    error = "the daemon died while starting this job; submit it again"
    if "starting" in job:
        if reaped := gpuq_preflight.reap(rc_file):
            job["reaped_pids"] = reaped
    elif left := gpuq_preflight.leftover_pids(rc_file):
        error += f"; processes {left} may be its own, check them by hand"
    job.update(
        state="lost",
        rc=None,
        ended=clock.now(),
        adopted=True,
        starting=False,
        error=error,
    )
    with open(paths.logs / f"{job['id']}.log", "a") as log:
        log.write(f"\ngpuq: lost: {error}\n")
    _save_job(path, job)


def _adopt_safely(target, job: dict, path: Path, gate: ServingGate) -> None:
    """One record that cannot be adopted is lost by itself; it must not end the daemon (2026-12-22: one record without a pid
    killed every daemon that was started, and nothing ran until the file was edited by hand)."""
    try:
        target(job, path, gate)
    except Exception as e:  # noqa: BLE001
        print(
            f"{time.strftime('%H:%M:%S')} adoption error {job['id']}: {e!r}", flush=True
        )
        if job_owned(job):  # never leave our own GPU process behind untracked
            _signal_tree(job["pid"], signal.SIGKILL)
        with contextlib.suppress(Exception):
            _patch_job(
                path,
                state="lost",
                rc=None,
                ended=clock.now(),
                adopted=True,
                paused=False,
                starting=False,
                error=f"adoption failed: {e!r}",
            )


def _adopt(job: dict, path: Path, gate: ServingGate | None = None) -> None:
    """Follow a job left running by an earlier daemon until it ends. Only a process proven to be the job's (``job_owned``) is
    ever signalled: after a reboot its pid may belong to anything, the production server included."""
    if not job.get("pid"):
        return _adopt_unstarted(job, path)
    gate = gate or ServingGate()
    if job.get("granting"):  # stopped before its first command: start it anew
        if job_owned(job):
            _signal_tree(job["pid"], signal.SIGKILL)
        return _back_in_queue(job, path, "slot")
    pid = job.get("pid")
    known = (
        job.get("pid_start") is not None
    )  # else written before start times were recorded: watched, never signalled
    seen_alive = False
    pauser = gpuq_lease.pauser_for(job, path, gate)
    serving_ok = gpuq_jobs.serving_ok(job)
    monitor = ContentionMonitor(job, path, paths.logs, _write, _read)
    last_sample = flag_sample_time(_read(monitor.flag))
    if (
        not job.get("cpu_samples")
        or last_sample is None
        or clock.now() - last_sample > MAX_POLL_GAP_S
    ):
        job["contended"] = True
        job.setdefault("contention_reasons", []).append("unmonitored_before_adoption")
        monitor.events.append(
            [
                last_sample
                if last_sample is not None
                else job.get("started", clock.now()),
                clock.now(),
            ]
        )
    monitor.record("adopt")
    why = None
    sigint_at = None
    log_path = paths.logs / f"{job['id']}.log"
    last_size, last_growth = -1, clock.now()
    while job_alive(job):
        seen_alive = True
        now = clock.now()
        if gate.enabled:
            gate.poll(now)
        cancelled = bool(_read(path).get("cancel"))
        if not known:
            pass  # neither paused nor resumed nor requeued: each of those is a signal
        elif cancelled:
            pauser.resume(now)
        elif not _priority_step(pauser, gate, now):
            pauser.step(gate, serving_ok, now)
            _requeue_ended(pauser)
        now = clock.now()
        monitor.poll(now)
        gpuq_lease.contended(job, pauser, monitor)
        _sample_peak(job, path, pid, now)
        deadline = (
            job.get("started", now) + job.get("timeout_s", 1200) + pauser.total(now)
        )
        try:
            size = log_path.stat().st_size
        except OSError:
            size = 0
        if size != last_size or pauser.paused:
            last_size, last_growth = size, now
        may_end = not known or job_owned(
            job
        )  # else its identity cannot be read now: tried again at the next poll
        stalled = not why and may_end and _stalled(job, now - last_growth)
        if stalled:
            with open(log_path, "a") as lg:
                lg.write(_stall_note(job) + "\n")
        ending = cancelled or stalled or (now > deadline and not pauser.paused)
        if not known and (ending or pauser.paused):
            why = "lost"
            job["error"] = (
                f"process {pid} may still run: this record has no process start time, so the queue does not signal it; check it by hand"
            )
            break
        if not why and ending and may_end:
            why = "cancelled" if cancelled else "stalled" if stalled else "timeout"
            sigint_at = now
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pid, signal.SIGINT)
        elif sigint_at is not None and may_end and now - sigint_at > 30:
            # Same escalation as _run_one: a job that ignores SIGINT must not hold the lane.
            sigint_at = now + 10**9
            _signal_tree(pid, signal.SIGKILL)
        time.sleep(
            min(POLL_S, CPU_TICK_S, gate.poll_s)
            if gate.enabled
            else min(POLL_S, CPU_TICK_S)
        )
    rc_file = paths.logs / f"{job['id']}.rc"
    try:
        rc = int(rc_file.read_text().strip())
    except (OSError, ValueError):
        rc = None
    if rc is None and not why:
        # A reboot or killed shell can leave an ordinary partial log without
        # writing the exit status. Absence of a traceback is not completion.
        state = "lost"
    else:
        state = why or ("done" if rc == 0 else "failed")
    if rc != 0 and known and _server_ended(pauser):
        state = "cancelled"
    if isinstance(pauser, gpuq_lease.LeasePauser):
        gpuq_lease.give_back(pauser.ledger, job)
    if pauser.paused:
        pauser.pauses[-1][1] = clock.now()
    if known:
        # leftovers carry this job's GPUQ_RC in their environment; the group number is trusted only when its leader was the job's
        # process a moment ago
        reaped = set(gpuq_preflight.reap(str(rc_file)))
        if seen_alive:
            reaped |= set(_sweep_group(pid))
        if reaped:
            job["reaped_pids"] = sorted(reaped)
    job.update(
        state=state,
        rc=rc,
        ended=clock.now(),
        adopted=True,
        pause_reason=None,
        pauses=pauser.pauses,
        paused=False,
    )
    monitor.record("end")
    with open(paths.logs / f"{job['id']}.log", "a") as log:
        log.write("\n" + monitor.summary() + "\n")
    _write(paths.logs / f"{job['id']}.pauses.json", {"pauses": pauser.pauses})
    if state != "lost" or known:  # else its process may still use the folder
        shutil.rmtree(paths.tmps / job["id"], ignore_errors=True)
    job["summary"] = result_summary(log_path)
    job["stale_outputs"] = stale_outputs(job)
    _save_job(path, job)


WAKE = threading.Event()


ENDING = (
    threading.Event()
)  # a worker is about to exit: the daemon joins it before choosing


def _wake_file() -> Path:
    return paths.root / "wake"


def _wake_mtime() -> float:
    try:
        return _wake_file().stat().st_mtime
    except OSError:
        return 0.0


def _poke_daemon() -> None:
    """submit / cancel tell the running daemon something changed (best effort, never fails a submit)."""
    with contextlib.suppress(OSError):
        _wake_file().touch()


def _wake_wait(timeout: float, seen: float) -> float:
    """Sleep up to ``timeout`` but return at once when a job ended in this daemon or a CLI poked the
    wake file. Returns the wake-file mtime now seen."""
    left = timeout
    while True:
        mtime = _wake_mtime()
        if WAKE.is_set() or mtime != seen:
            WAKE.clear()
            return mtime
        if left <= 1e-9:
            return mtime
        step = min(WAKE_POLL_S, left)
        time.sleep(step)
        left -= step


def _execute(job: dict, path: Path, gate: ServingGate) -> None:
    """Contain a runner error for normal and preempting jobs alike."""
    print(f"{time.strftime('%H:%M:%S')} run {job['id']}", flush=True)
    _dlog("started", job=job["id"], device=job.get("device", "m5"))
    try:
        if job.get("device") == "m3":
            _run_remote(job, path)
        else:
            _run_one(job, path, gate)
    except Exception as e:  # noqa: BLE001 - a full disk etc. must not stop the queue
        print(f"{time.strftime('%H:%M:%S')} job error {job['id']}: {e!r}", flush=True)
        # Never leave an untracked GPU process behind after a runner error.
        pid = job.get("pid")
        if pid and pid > 1 and job_owned(job):
            _signal_tree(pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            pauser = Pauser(job, path)
            ended = clock.now()
            if pauser.paused:
                pauser.pauses[-1][1] = ended
            job.update(
                state="failed",
                rc=None,
                ended=ended,
                error=repr(e),
                paused=False,
                pause_reason=None,
                pauses=pauser.pauses,
            )
            _write(paths.logs / f"{job['id']}.pauses.json", {"pauses": pauser.pauses})
            _write(path, job)
    print(f"{time.strftime('%H:%M:%S')} end {job['id']} {job['state']}", flush=True)
    for sib in _cancel_siblings(job):
        print(f"{time.strftime('%H:%M:%S')} cancel {sib} (sibling failed)", flush=True)
    ended = job.get("ended")
    _dlog(
        "lane released",
        job=job["id"],
        device=job.get("device", "m5"),
        release_lag_s=f"{time.time() - ended:.3f}" if ended else "?",
    )
    ENDING.set()
    WAKE.set()


_COUNTER = re.compile(r"-(r?\d+)$")  # not "27b", "32k": sizes, not counters


def _stem(label: str) -> str:
    """'wide8-api-small-r1' -> 'wide8-api-small': the label without its run counters."""
    while True:
        cut = _COUNTER.sub("", label)
        if cut == label:
            return label
        label = cut


TERMINAL_STATES = {"done", "failed", "timeout", "stalled", "cancelled", "lost"}


def _cancel_orphans(tick: list[dict]) -> list[str]:
    """A child job (env GPUQ_PARENT_JOB = the submitting job's id) whose parent has ended in any way (done, failed, stalled, cancelled,
    timeout, lost) is cancelled, pending or running: nothing is waiting for its result any more (12-20 19:14: a quality parent died
    by stall and its 13 capture children, 54 GB each, ran on beside production)."""
    states = {j["id"]: j["state"] for j in tick}
    out = []
    for j in tick:
        if j["state"] not in ("pending", "running") or j.get("cancel"):
            continue
        parent = (j.get("env") or {}).get(PARENT_ENV)
        if not parent or parent == j["id"]:
            continue
        pstate = states.get(parent)
        if pstate is None:
            rec = _read(paths.jobs / f"{parent}.json")
            pstate = rec.get("state") if rec else None
        if pstate in TERMINAL_STATES:
            _patch_job(
                paths.jobs / f"{j['id']}.json",
                cancel=True,
                cancel_reason=f"parent {parent} {pstate}",
            )
            j["cancel"] = True
            out.append(j["id"])
    return out


_REP = re.compile(r"-r\d+(-\d+)?$")  # "-r3", "-r3-0800": a repetition by its name


def _same_work(a: dict, b: dict) -> bool:
    """Two jobs of one label stem are repetitions of each other: both are named -rN, or their commands differ in nothing but the label
    and the output path. "-40" and "-160" can as well be sizes (sonnet-s38-curve-40 failed and cancelled -20, -80 and -160)."""
    la, lb = a.get("label") or "", b.get("label") or ""
    if _stem(la) != _stem(lb):
        return False
    if _REP.search(la) and _REP.search(lb):
        return _REP.sub("", la) == _REP.sub("", lb)

    return bool(a.get("cmd")) and arg_key(a) == arg_key(b)


def _cancel_siblings(job: dict) -> list[str]:
    """A failed rep usually fails the same way in its siblings (``_same_work``,
    submitted within an hour of it): cancel those still pending instead of letting
    each one load the model and fail. The owner resubmits after fixing the cause."""
    if job.get("state") not in ("failed", "stalled"):
        return []
    if _stem(job.get("label") or "") in ("", job.get("label")):
        return []
    cancelled = []
    for j in _jobs():
        if (
            j["state"] == "pending"
            and not j.get("cancel")
            and j["id"] != job["id"]
            and _same_work(job, j)
            and abs(j.get("submitted", 0) - job.get("submitted", 0)) < 3600
        ):
            _patch_job(
                paths.jobs / f"{j['id']}.json",
                cancel=True,
                cancel_reason=f"sibling {job['id']} {job['state']} rc={job.get('rc')}",
            )
            cancelled.append(j["id"])
    return cancelled


M3_IDLE_PROBE_S = 60.0


_m3_idle_cache: dict = {"at": -1e9, "ok": False}


def _m3_owner_idle(now: float | None = None, probe=None) -> bool:
    """The M3 lane dispatches only while the laptop's owner has been away a while. Probed
    at most once a minute and only when an M3 job is pending; an unknown answer (laptop
    asleep or off the network) counts as busy. The answer is in m3-idle.json for status.
    GPUQ_M3_IDLE_S (default 300) sets the idle time; 0 turns the check off."""
    need = float(os.environ.get("GPUQ_M3_IDLE_S", 300))
    if need <= 0:
        return True
    now = time.monotonic() if now is None else now
    if now - _m3_idle_cache["at"] < M3_IDLE_PROBE_S:
        return bool(_m3_idle_cache["ok"])
    if not any(
        j["state"] == "pending"
        and j.get("device") in ("m3", "any")
        and not j.get("cancel")
        for j in _jobs()
    ):
        return bool(_m3_idle_cache["ok"])
    if probe is None:
        import gpuq_remote

        probe = gpuq_remote.user_idle_s
    idle = probe(os.environ)
    ok = idle is not None and idle >= need
    _m3_idle_cache.update(at=now, ok=ok)
    _write(
        paths.root / "m3-idle.json",
        {"idle_s": idle, "need_s": need, "dispatch": ok, "checked": clock.now()},
    )
    return ok


def hold_until(text: str, now: float, tomorrow: bool = False) -> float:
    """HH:MM as the next such time (epoch seconds)."""
    try:
        hour, minute = (int(x) for x in text.split(":"))
        day = time.localtime(now)
        at = time.mktime(
            (day.tm_year, day.tm_mon, day.tm_mday, hour, minute, 0, 0, 0, -1)
        )
    except ValueError:
        raise ValueError(f"--until {text!r}: write HH:MM, for example 14:30") from None
    if not (0 <= hour < 24 and 0 <= minute < 60):
        raise ValueError(f"--until {text!r}: write HH:MM, for example 14:30")
    if at <= now or tomorrow and at - now < 12 * 3600:
        t = time.localtime(now)
        at = time.mktime(
            (t.tm_year, t.tm_mon, t.tm_mday + 1, hour, minute, 0, 0, 0, -1)
        )
    if at - now > 12 * 3600 and not tomorrow:
        raise ValueError(
            f"--until {text} is {(at - now) / 3600:.1f} h away (that time has passed today, or is far off): add --tomorrow to mean it"
        )
    return at


def hold(until: str, reason: str = "", owner: str = "", tomorrow: bool = False) -> int:
    """Start nothing new until the given time. What runs keeps running and is named; paused jobs stay paused or continue as
    production allows. A second hold replaces the first; `release` or the time ends it. A script names itself as ``owner``: it can
    neither replace nor release a hold that is not its own (exit code 3)."""
    now = clock.now()
    try:
        at = hold_until(until, now, tomorrow)
    except ValueError as e:
        print(f"gpuq: {e}", file=sys.stderr)
        return 2
    paths.root.mkdir(parents=True, exist_ok=True)
    record = {"until": at, "since": now, "reason": reason, "owner": owner}
    with job_lock(paths.root / "hold.json"):
        if owner and not _own_hold(owner):
            print(f"gpuq: {gpuq_views.hold_line([], now)}: left as it is")
            return 3
        _write(paths.root / "hold.json", record)
    print(gpuq_views.hold_line(_jobs(), now))
    return 0


def _own_hold(owner: str) -> bool:
    """No hold is active, or it is ``owner``'s."""
    held = gpuq_views.hold_state()
    return not held or held.get("owner", "") == owner


def release(owner: str = "") -> int:
    paths.root.mkdir(parents=True, exist_ok=True)
    with job_lock(paths.root / "hold.json"):
        held = gpuq_views.hold_state()
        if owner and not _own_hold(owner):
            print("gpuq: the hold is somebody else's: left as it is")
            return 3
        (paths.root / "hold.json").unlink(missing_ok=True)
    print("gpuq: released" if held else "gpuq: there was no hold")
    _poke_daemon()
    return 0


def restart(max_wait_s: float = 4 * 3600, abandon_remote: bool = False) -> int:
    """Restart the daemon without touching a timing measurement: stop dispatching,
    wait until no unpaused local job is running, then replace the daemon. Restarting under
    a quiet job adds CPU noise to it; a paused backlog job is simply adopted.
    A laptop (m3) job is not waited for: its worker, ssh session and result rsync live in the
    daemon, and the new daemon's adoption stops it and marks it lost. So a running m3 job
    makes the restart refuse (rc 2) unless abandon_remote says to lose it."""
    remote = remote_running(_jobs()) if _daemon_running() else []
    if remote and not abandon_remote:
        print(
            "gpuq: restart refused: laptop job(s) "
            + ", ".join(f"{j['id']} ({j.get('label') or '-'})" for j in remote)
            + " run inside the daemon and cannot survive a restart (adoption would stop them and mark them lost). "
            "Wait for them, or pass --abandon-remote to lose them."
        )
        return 2
    (paths.root / "drain").write_text(f"{os.getpid()} {clock.now()}")
    try:
        end = time.monotonic() + max_wait_s
        clear = 0  # two looks a tick apart: a start that passed the drain check just before the flag was written shows up in the second
        while True:
            busy = [
                j["id"] for j in restart_blockers(_jobs(), job_alive, _daemon_running())
            ]
            clear = 0 if busy else clear + 1
            if clear == 2:
                break
            if time.monotonic() > end:
                print(f"gpuq: still running after {max_wait_s:.0f}s: {busy}")
                return 1
            time.sleep(POLL_S)
        pid = _daemon_pid()
        if pid is None:
            print(
                "gpuq: restart refused: a daemon holds daemon.lock, but the pid written there is not a gpuq daemon; nothing was signalled"
            )
            return 1
        if pid:
            os.kill(pid, signal.SIGTERM)
            # wait for the lock, not for the process: an exiting process is no longer listed while it still holds the lock, and
            # _ensure_daemon would then start nothing
            gone_by = time.monotonic() + 60
            while _daemon_running():
                if time.monotonic() > gone_by:
                    print(f"gpuq: the old daemon {pid} still holds the lock after 60s")
                    return 1
                time.sleep(0.1)
    finally:
        (paths.root / "drain").unlink(missing_ok=True)
    _ensure_daemon()
    print("gpuq: daemon restarted")
    return 0


def _daemon_pid() -> int | None:
    """The running daemon's pid, 0 when none runs, None when daemon.lock names some other process. The file keeps the pid of a dead
    daemon, so the number counts only while the lock is held and the process is a gpuq daemon."""
    if not _daemon_running():
        return 0
    try:
        pid = int((paths.root / "daemon.lock").read_text().strip())
    except (OSError, ValueError):
        return 0
    args = gpuq_preflight.ps_run(
        ["ps", "-ww", "-o", "args=", "-p", str(pid)], timeout=5
    ).stdout
    return pid if "gpuq" in args and "_daemon" in args else None


def _adoption_order(jobs: list[dict]) -> list[dict]:
    """Running jobs left by a previous daemon, already-exited ones first: adopting a
    live job blocks until it ends, and a finished job must not look running meanwhile."""
    running = [j for j in jobs if j["state"] == "running"]
    return sorted(running, key=lambda j: (job_alive(j), bool(j.get("paused"))))


PAUSE_FILE = paths.root / "console-pause.json"


_timing_job = timing_job  # one definition (gpuq_serving): timing jobs wait for a fully idle production


def sync_console_pause(jobs: list[dict], path: Path | None = None) -> None:
    """Write the console pause file while a timing job runs (reason = its label, until = start +
    timeout) and remove it when none does. Atomic; rewritten only when its content changes."""
    path = path or PAUSE_FILE
    live = [
        j
        for j in jobs
        if j.get("state") == "running" and not j.get("paused") and _timing_job(j)
    ]
    try:
        if not live:
            path.unlink(missing_ok=True)
            return
        job = min(live, key=lambda j: j.get("started") or 0)
        until = (job.get("started") or clock.now()) + float(job.get("timeout_s") or 0)
        data = {"pause": True, "until": until, "reason": job.get("label") or job["id"]}
        if _read(path) != data:
            _write(path, data)
    except OSError:
        pass


def daemon() -> None:
    paths.root.mkdir(parents=True, exist_ok=True)
    lock = open(paths.root / "daemon.lock", "a")  # noqa: SIM115 - held for the daemon's lifetime
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    lock.seek(0)
    lock.truncate()
    lock.write(str(os.getpid()))
    lock.flush()
    machine = open(machine_lock_path(), "a")  # noqa: SIM115 - held for the daemon's lifetime
    try:
        fcntl.flock(machine, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        _dlog(
            "not started: another queue runs the jobs of this machine",
            owner=other_queue(),
        )
        return
    machine.truncate(0)
    machine.write(str(paths.root.resolve()))
    machine.flush()
    _write(
        paths.root / "daemon-capabilities.json",
        {"pid": os.getpid(), "devices": ["m5", "m3"]},
    )
    sync_console_pause(
        _jobs()
    )  # a stale file from a dead daemon goes before anything runs
    idle_since = clock.now()
    archived_at = -1e18
    gate = ServingGate()
    gate.cpu = QuietGate()
    workers: dict[str, threading.Thread] = {}
    adopted = False
    errors: list[BaseException] = []

    def lane_work(target, *args):
        try:
            target(*args)
        except BaseException as exc:
            errors.append(exc)

    wake_seen = _wake_mtime()
    while True:
        joined = 0.2 if ENDING.is_set() else 0.001
        ENDING.clear()
        for worker in workers.values():
            worker.join(timeout=joined)
        if errors:
            raise errors[0]
        gate.configure(load_serving_config())
        if (
            time.monotonic() - archived_at > 3600
        ):  # old finished records leave the live scan (GPUQ_ARCHIVE_DAYS)
            archived_at = time.monotonic()
            if n := archive_old():
                _dlog("archived finished jobs", n=n)
        tick = _jobs()  # one snapshot per tick; only a lane that re-reads state after a change takes another
        sync_console_pause(tick)
        if not adopted:
            by_lane: dict[str, list[dict]] = {}
            for j in _adoption_order(tick):
                by_lane.setdefault(j.get("device", "m5"), []).append(j)

            def adopt_lane(lane, rows):
                target = _adopt_remote if lane == "m3" else _adopt
                for row in rows:
                    _adopt_safely(target, row, paths.jobs / f"{row['id']}.json", gate)
                    state = _read(paths.jobs / f"{row['id']}.json").get("state")
                    print(
                        f"{time.strftime('%H:%M:%S')} end {row['id']} {state} (adopted)",
                        flush=True,
                    )
                    row["state"] = state
                    for sib in _cancel_siblings(row):
                        print(
                            f"{time.strftime('%H:%M:%S')} cancel {sib} (sibling failed)",
                            flush=True,
                        )

            for lane, rows in by_lane.items():
                worker = threading.Thread(
                    target=lane_work, args=(adopt_lane, lane, rows)
                )
                workers[lane] = worker
                worker.start()
            adopted = True
            tick = (
                _jobs()
            )  # adoption ran inside the loop above on other threads: re-read once
        workers = {lane: t for lane, t in workers.items() if t.is_alive()}
        if gate.cpu is not None and "m5" in workers:
            # Keep the quiet-window sampler running while a job holds the lane (carry-over); an
            # idle lane is sampled by admission itself.
            running = next(
                (
                    j.get("pid")
                    for j in tick
                    if j["state"] == "running"
                    and j.get("device", "m5") == "m5"
                    and j.get("pid")
                    and not j.get("paused")
                ),
                None,
            )
            gate.cpu.observe(clock.now(), running)
        if gate.enabled and "m5" not in workers:
            gate.poll()
            gate.acknowledge(True)
        for orphan in _cancel_orphans(tick):
            print(
                f"{time.strftime('%H:%M:%S')} cancel {orphan} (parent ended)",
                flush=True,
            )
        for j in tick:
            if j["state"] == "pending" and j.get("cancel"):
                _release_quiet_hold(j, clock.now())
                _patch_job(
                    paths.jobs / f"{j['id']}.json", state="cancelled", ended=clock.now()
                )
                j["state"] = "cancelled"
        # Reserve/mark each winner before evaluating the next lane (any runs once).
        for lane in ("m5", "m3"):
            if (
                lane in workers
                or lane == "m3"
                and (paths.root / "m3-quarantine.json").exists()
                or start_block()
            ):
                continue
            if lane == "m3" and not _m3_owner_idle():
                continue
            jobs = (
                tick if lane == "m5" else _jobs()
            )  # m3 takes its own copy: m5 admission annotates its rows
            eligible = [j for j in jobs if j.get("device", "m5") in {lane, "any"}]
            if lane == "m5":
                job = _admit(eligible, gate)
            else:
                job = _pick(
                    eligible,
                    _m3_eligible,
                )
            if job is None:
                continue
            _dlog("winner chosen", job=job["id"], lane=lane, label=job.get("label"))
            if not _claim(job, lane):
                continue
            path = paths.jobs / f"{job['id']}.json"
            worker = threading.Thread(
                target=lane_work, args=(_execute, job, path, gate)
            )
            workers[lane] = worker
            worker.start()
            worker.join(timeout=0.001)
            if errors:
                raise errors[0]
        if workers or any(j["state"] == "pending" for j in tick):
            idle_since = clock.now()
        elif clock.now() - idle_since > IDLE_EXIT_S:
            # the tick snapshot is older than admission: a submit that landed since must not be left without a daemon
            if any(j["state"] == "pending" for j in _jobs()):
                idle_since = clock.now()
            else:
                return
        wake_seen = _wake_wait(POLL_S, wake_seen)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="op", required=True)
    for name in ("submit", "run"):
        p = sub.add_parser(name)
        p.add_argument("--label", default="job")
        p.add_argument("--device", choices=("m5", "m3", "any"), default="m5")
        p.add_argument(
            "--timeout",
            type=timeout_minutes,
            default=20.0,
            help="minutes, or an explicit duration such as 90m / 2h (default 20m); above 4 hours requires --long",
        )
        p.add_argument(
            "--long",
            action="store_true",
            help="confirm a timeout above 240 minutes (4 hours)",
        )
        p.add_argument("--priority", type=int, default=0, help="higher runs first")
        p.add_argument(
            "--precheck",
            default=None,
            help="CPU-only shell command run before queueing; a nonzero exit refuses the submit (nothing is queued)",
        )
        p.add_argument(
            "--gate",
            action="store_true",
            help="verdict job (release gate): runs before every ordinary job of the same priority",
        )
        p.add_argument(
            "--short",
            action="store_true",
            help=f"assert a short verification job: timeout capped at {SHORT_MIN:g} min (killed beyond it); may run between the cells of long suites",
        )
        p.add_argument(
            "--stall",
            "--stall-min",
            dest="stall",
            type=float,
            default=None,
            help="minutes without log output before the job is killed as stalled (default 10, 180 for a yunshu-verify quality parent; 0 disables)",
        )
        p.add_argument(
            "--serving-ok",
            action="store_true",
            help="bypass the production-idle gate and serving pauses (CPU-only jobs)",
        )
        p.add_argument(
            "--workload",
            default=None,
            help="what the job measures besides its label (the model of a verify A/B job): memory is learned per label stem + workload",
        )
        p.add_argument(
            "--mem-gb",
            type=float,
            default=None,
            help=f"unified memory the job needs (default {DEFAULT_MEM_GB:g}, 0 with --serving-ok)",
        )
        p.add_argument(
            "--out",
            action="append",
            default=[],
            help="expected output path (repeatable)",
        )
        p.add_argument(
            "--expect-complete",
            action="store_true",
            help="require a line containing complete in every output",
        )
        p.add_argument(
            "--quiet",
            action="store_true",
            help="timing measurement: wait for a quiet CPU before starting and treat contention as untrustworthy",
        )
        p.add_argument(
            "--cpu-threshold",
            type=float,
            help="summed foreign CPU percent (default 150)",
        )
        p.add_argument(
            "--quiet-window", type=float, help="continuous quiet seconds (default 20)"
        )
        p.add_argument(
            "--quiet-max-wait",
            type=float,
            help="maximum CPU wait seconds (default 300)",
        )
        p.add_argument(
            "--allow-spaced-args",
            action="store_true",
            help="submit an argv element that contains whitespace and looks like several arguments as one argument (default: refused)",
        )
        p.add_argument("cmd", nargs=argparse.REMAINDER)
    wp = sub.add_parser("wait")
    wp.add_argument(
        "--max-seconds",
        type=float,
        help="return 2 if still pending after this many seconds",
    )
    wp.add_argument("ids", nargs="+")
    sub.add_parser("status")
    sub.add_parser("restart").add_argument("--abandon-remote", action="store_true")
    sub.add_parser(
        "archive", help="move finished jobs older than --days into jobs/archive/"
    ).add_argument(
        "--days", type=float, default=None, help="default GPUQ_ARCHIVE_DAYS (7)"
    )
    sub.add_parser("stats").add_argument("--hours", type=float, default=24.0)
    sub.add_parser("log").add_argument("id")
    sub.add_parser("cancel").add_argument("id")
    rp = sub.add_parser(
        "reprioritize",
        help="change pending priority; does not add the job to WINDOW_FIRST",
    )
    rp.add_argument("id")
    rp.add_argument("priority", type=int)
    hp = sub.add_parser(
        "hold", help="start nothing new until a time; running jobs go on"
    )
    hp.add_argument(
        "--until", required=True, metavar="HH:MM", help="the next such time"
    )
    hp.add_argument("--reason", default="", help="shown in status")
    hp.add_argument(
        "--tomorrow", action="store_true", help="the time is more than 12 h away"
    )
    rp = sub.add_parser("release", help="end the hold now")
    for x in (hp, rp):
        x.add_argument(
            "--owner",
            default="",
            help="for scripts: touch only a hold of this owner (else exit 3)",
        )
    sub.add_parser("_daemon")
    sub.add_parser("digest", add_help=False)  # flags handled by gpuq_digest.py
    sub.add_parser("report", add_help=False)  # flags handled by gpuq_report.py
    sub.add_parser(
        "ledger",
        help="per-day GPU-min by purpose: useful / control / re-measure / discarded / verdict FAIL / failed / cancelled (--days N, default 7; --causes lists the top 10 reasons)",
    )
    if sys.argv[1:2] == ["ledger"]:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
        from yunshu_verify import costs  # noqa: PLC0415

        days = (
            int(sys.argv[3]) if sys.argv[2:3] == ["--days"] and len(sys.argv) > 3 else 7
        )
        print(costs.render_ledger(costs.ledger(paths.jobs.parent, days)), end="")
        if "--causes" in sys.argv:
            print(
                "\nTop causes of lost GPU-min:\n\n"
                + costs.render_causes(costs.causes(paths.jobs.parent, days)),
                end="",
            )
        return 0
    if sys.argv[1:2] == ["report"]:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import gpuq_report  # noqa: PLC0415

        return gpuq_report.main(sys.argv[2:])
    if sys.argv[1:2] == ["digest"]:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import gpuq_digest  # noqa: PLC0415

        return gpuq_digest.main(sys.argv[2:])
    a = ap.parse_args()
    if a.op in ("submit", "run"):
        cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
        if not cmd:
            ap.error("missing command after --")
        try:
            jid = submit(
                cmd,
                a.label,
                a.timeout,
                a.priority,
                a.stall,
                a.serving_ok,
                a.mem_gb,
                a.out,
                a.expect_complete,
                a.quiet,
                {
                    k: v
                    for k, v in dict(
                        threshold_pct=a.cpu_threshold,
                        window_s=a.quiet_window,
                        max_wait_s=a.quiet_max_wait,
                    ).items()
                    if v is not None
                },
                device=a.device,
                gate=a.gate,
                short=a.short,
                precheck=a.precheck,
                allow_spaced_args=a.allow_spaced_args,
                workload=a.workload,
                long=a.long,
            )
        except ValueError as e:
            print(f"gpuq: {e}", file=sys.stderr)
            return 1
        print(jid, flush=True)
        return wait([jid]) if a.op == "run" else 0
    if a.op == "wait":
        if a.max_seconds is not None and a.max_seconds < 0:
            ap.error("--max-seconds must be nonnegative")
        return wait(a.ids, a.max_seconds, tend=_keep_served)
    if a.op == "status":
        status()
    elif a.op == "log":
        path = paths.logs / f"{a.id}.log"
        if path.exists():
            sys.stdout.write(path.read_text())
        else:
            # A pending job has no log yet; say so instead of raising FileNotFoundError.
            state = _read(job_path(a.id)).get("state", "unknown")
            print(f"no log yet (job {state})")
    elif a.op == "stats":
        stats(a.hours)
    elif a.op == "archive":
        print(f"archived {archive_old(days=a.days)} finished jobs into {paths.archive}")
    elif a.op == "restart":
        sys.exit(restart(abandon_remote=a.abandon_remote))
    elif a.op == "hold":
        return hold(a.until, a.reason, a.owner, a.tomorrow)
    elif a.op == "release":
        return release(a.owner)
    elif a.op == "cancel":
        path = job_path(a.id)
        _patch_job(path, cancel=True)
    elif a.op == "reprioritize":
        # only queued work moves; a job that already started keeps the priority it ran with
        if not _reprioritize(paths.jobs / f"{a.id}.json", a.priority):
            print(f"gpuq: {a.id} is not pending", file=sys.stderr)
            return 1
        print(
            f"gpuq: {a.id} priority set to {a.priority}; this does not add it to WINDOW_FIRST. In a speed window only that list grants first-group order; other jobs keep their own_priority for new-work/backlog order."
        )
    elif a.op == "_daemon":
        # A daemon started from a background shell job inherits SIGINT ignored,
        # and so would every job: timeouts and cancels (SIGINT first) would then
        # wait 30 s for the SIGKILL fallback. Jobs inherit the default instead.
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        daemon()
    return 0


if __name__ == "__main__":
    sys.exit(main())
