"""GPU job queue: independent M5 timing and M3 correctness slots.

Benchmarks on a single Apple GPU are only meaningful when nothing else is on it,
so every GPU job goes through this queue. ``submit`` returns at once; a single
background daemon (started on demand, exits when idle) runs jobs in priority,
then FIFO order, each under a timeout, with output in a log file. Waiting is a
plain local process (``wait``), so whoever submitted can block on completion
without polling anything else.

    gpuq submit [--label L] [--timeout MIN] [--priority N] [--gate] [--short] [--serving-ok] [--mem-gb G] -- cmd args...
    gpuq wait [--max-seconds N] ID [ID ...]  # exit 0 verified / 1 failed / 2 unfinished / 3 contended perf
    gpuq run [opts] -- cmd ...   # submit + wait (drop-in for the old gpu_run.sh)
    gpuq status                  # queue table (paused / waiting-idle / waiting-mem columns)
    gpuq log ID                  # print a job's log
    gpuq cancel ID               # drop a pending job or stop a running one
    gpuq digest [--label-prefix X] [--since 6h] [--peek]  # jobs finished since the last digest, failures and empty outputs flagged

Serving awareness (optional; docs/guides/SERVE_AND_DEVELOP.md): with production server URLs configured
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
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(os.environ.get("GPUQ_DIR", "~/.cache/yunshu/gpuq")).expanduser()
JOBS = ROOT / "jobs"
LOGS = ROOT / "logs"
# Every job's temp files (Core ML compiles, pytest, HF, MLX scratch) go to a per-job dir next to the queue, removed when
# the job ends: the default TMPDIR is the system disk, where stale ANE compiles piled up to 480 GB (2026-10-25).
TMPS = ROOT / "tmp"
IDLE_EXIT_S = 600
STALL_S = 600  # a job whose log stops growing this long is stopped as "stalled"
POLL_S = 2.0  # fallback tick; job end and submit wake the scheduler at once (see WAKE_FILE / _wake_wait)
WAKE_POLL_S = 0.125  # a power of two, so chunked sleeps sum exactly to POLL_S
DEFAULT_MEM_GB = 24.0
DEFAULT_RESERVE_GB = 16.0
CLAIM_LOCK = threading.Lock()
# Short-job lane: a job declaring --timeout <= SHORT_MIN minutes may run between the cells of a
# long suite (see _interleave_choice). Env: GPUQ_SHORT_MIN, GPUQ_SHORT_WAIT_S, GPUQ_SHORT_SHARE.
SHORT_MIN = float(os.environ.get("GPUQ_SHORT_MIN", 10))
SHORT_WAIT_S = float(os.environ.get("GPUQ_SHORT_WAIT_S", 5 * 60))
SHORT_SHARE = float(os.environ.get("GPUQ_SHORT_SHARE", 0.15))
SHORT_WINDOW_S = 2 * 3600
# Line holding (see _hold_filter): the line running long jobs keeps the M5 lane while it has more, waits
# HOLD_GAP_S for its next batch, and yields after HOLD_MAX_S of tenure. Env: GPUQ_HOLD_GAP_S, GPUQ_HOLD_MAX_S.
# 30 s: a chain only needs the time to submit its next job (the idle-gap analysis found the old 120 s
# left the GPU idle ~54 min/week while another line's job waited).
HOLD_GAP_S = float(os.environ.get("GPUQ_HOLD_GAP_S", 30))
HOLD_MAX_S = float(os.environ.get("GPUQ_HOLD_MAX_S", 4 * 3600))
HOLD_WAIT_MAX_S = float(os.environ.get("GPUQ_HOLD_WAIT_MAX_S", 60 * 60))
# Filler: while the head job waits only for a quiet CPU, an idle GPU runs one job that needs no quiet CPU.
FILLER_WAIT_S = float(os.environ.get("GPUQ_FILLER_WAIT_S", 30))
FILLER_MAX_MIN = float(os.environ.get("GPUQ_FILLER_MAX_MIN", 30))
# A p<0 backlog job starts only after the M5 lane has been idle this long: a chain (an A/B run's stages)
# submits its next job seconds after the last ended, and a backlog job that took the gap blocked it for an hour.
BACKLOG_GRACE_S = float(os.environ.get("GPUQ_BACKLOG_GRACE_S", 90))
# a long p<0 job also waits while any p>=0 M5 job was submitted within this window (owners active)
BACKLOG_ACTIVE_S = float(os.environ.get("GPUQ_BACKLOG_ACTIVE_S", 900))
# A p<0 job is admitted once the M5 has run nothing for this long, whatever the host is doing: the quiet-window and the "lines are active"
# holds protect a TIMED job from contention, and an idle GPU has no timed job to protect (11-24: nine p-1 jobs sat in wait-slot, up to 29 h,
# on an idle GPU while agents kept the host busy).
IDLE_ADMIT_S = float(os.environ.get("GPUQ_IDLE_ADMIT_S", 600))

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpuq_preflight  # noqa: E402
from gpuq_contention import (  # noqa: E402
    ENV,
    MAX_POLL_GAP_S,
    ContentionMonitor,
    QuietGate,
    busy_foreign_models,
    contention_config,
    flag_sample_time,
    foreign_model_reason,
    job_lock,
    requires_quiet,
)


def _now() -> float:
    return time.time()


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def _write(path: Path, data: dict) -> None:
    # CLI cancellation and daemon updates can write the same job concurrently.
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
    ) as f:
        tmp = Path(f.name)
        try:
            json.dump(data, f, indent=1)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------- serving gate


def load_serving_config() -> dict:
    """Serving settings: $GPUQ_DIR/serving.json (re-read every loop) overridden by GPUQ_* env vars.

    Without URLs the gate is off and the queue behaves exactly as before."""
    cfg = _read(ROOT / "serving.json")
    env = os.environ
    if env.get("GPUQ_SERVING_URLS"):
        cfg["urls"] = [
            u.strip() for u in env["GPUQ_SERVING_URLS"].split(",") if u.strip()
        ]
    for key, var in (
        ("idle_start_s", "GPUQ_IDLE_START_S"),
        ("idle_resume_s", "GPUQ_IDLE_RESUME_S"),
        ("poll_s", "GPUQ_SERVING_POLL_S"),
        ("reserve_gb", "GPUQ_RESERVE_GB"),
    ):
        if env.get(var):
            cfg[key] = float(env[var])
    if env.get("GPUQ_SERVING_KEY"):
        cfg["api_key"] = env["GPUQ_SERVING_KEY"]
    if isinstance(cfg.get("urls"), str):
        cfg["urls"] = [cfg["urls"]]
    return cfg


def _fetch_busy(url: str, key: str | None, timeout: float = 2.0) -> bool:
    """True if the production server has active or queued requests. Reads counts only (never prompts).

    Connection refused = server down = nobody is being served = idle. Any other failure (timeout, 5xx, bad
    JSON) is treated as busy: an unresponsive server may well be mid-request, so fail closed."""
    req = urllib.request.Request(url.rstrip("/") + "/v1/yunshu/status")
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            reqs = json.loads(r.read()).get("requests") or {}
        return int(reqs.get("active") or 0) > 0 or int(reqs.get("queued") or 0) > 0
    except urllib.error.URLError as e:
        return not isinstance(e.reason, ConnectionRefusedError)
    except ConnectionRefusedError:
        return False
    except Exception:  # noqa: BLE001 - unknown state counts as busy
        return True


class ServingGate:
    """Tracks whether every production server has been idle, and for how long."""

    def __init__(self, fetch=None) -> None:
        self.cfg: dict = {}
        self.cpu = None
        self.fetch = fetch or _fetch_busy
        self.idle_since: float | None = None

    def configure(self, cfg: dict) -> None:
        self.cfg = cfg
        if not self.enabled:
            self.idle_since = None

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.get("urls") or self.cfg.get("activity_files"))

    @property
    def poll_s(self) -> float:
        return float(self.cfg.get("poll_s", 1.0))

    @property
    def idle_start_s(self) -> float:
        return float(self.cfg.get("idle_start_s", 120.0))

    @property
    def idle_resume_s(self) -> float:
        return float(self.cfg.get("idle_resume_s", 30.0))

    @property
    def reserve_gb(self) -> float:
        return float(self.cfg.get("reserve_gb", DEFAULT_RESERVE_GB))

    def poll(self, now: float | None = None) -> bool:
        """Query every server; return True when any is busy."""
        now = _now() if now is None else now
        key = self.cfg.get("api_key")
        busy = False
        for url in self.cfg.get("urls", []):
            busy = self.fetch(url, key) or busy
        for filename in self.cfg.get("activity_files", []):
            try:
                activity = json.loads(Path(filename).read_text())
                busy = int(activity["active"]) > 0 or busy
                if activity.get("schema") != 1:
                    busy = True
            except (OSError, ValueError, KeyError, TypeError):
                busy = True  # missing / corrupt local handshake fails closed
        if busy:
            self.idle_since = None
        elif self.idle_since is None:
            self.idle_since = now
        return busy

    def acknowledge(self, safe: bool) -> None:
        """Fresh ticket acknowledgement, only after research is observed stopped."""
        if not safe:
            return
        for filename in self.cfg.get("activity_files", []):
            try:
                activity = json.loads(Path(filename).read_text())
                if activity.get("schema") != 1 or not activity.get("ticket"):
                    continue
                _write(
                    Path(str(filename) + ".ack"),
                    {"ticket": activity["ticket"], "safe": True, "updated": _now()},
                )
            except (OSError, ValueError, TypeError):
                pass

    @property
    def busy(self) -> bool:
        return self.enabled and self.idle_since is None

    def idle_for(self, now: float | None = None) -> float:
        if self.idle_since is None:
            return 0.0
        return (_now() if now is None else now) - self.idle_since

    def may_start(self, now: float | None = None) -> bool:
        return (not self.enabled) or self.idle_for(now) >= self.idle_start_s

    def may_resume(self, now: float | None = None) -> bool:
        return (not self.enabled) or self.idle_for(now) >= self.idle_resume_s


def free_memory_gb() -> float | None:
    """Memory a new job could use without squeezing the production server (GB), or None if unknown."""
    try:
        import psutil  # type: ignore[import-not-found,unused-ignore]

        return float(psutil.virtual_memory().available) / 1e9
    except Exception:  # noqa: BLE001
        pass
    try:
        out = subprocess.run(
            ["vm_stat"], capture_output=True, text=True, timeout=5, check=True
        ).stdout
        page, pages = 16384, 0
        for line in out.splitlines():
            if "page size of" in line:
                page = int(line.split("page size of")[1].split()[0])
            for k in (
                "Pages free",
                "Pages inactive",
                "Pages speculative",
                "Pages purgeable",
            ):
                if line.startswith(k):
                    pages += int(line.split(":")[1].strip().rstrip("."))
        return pages * page / 1e9
    except Exception:  # noqa: BLE001
        return None


def mem_blocked(job: dict, gate: ServingGate, free=free_memory_gb) -> bool:
    """True when starting `job` would leave less than the production reserve free.

    Only active with a serving config (or an explicit reserve_gb); otherwise the queue is unchanged."""
    if not gate.enabled and "reserve_gb" not in gate.cfg:
        return False
    need = float(job.get("mem_gb") or 0)
    if need <= 0:
        return False
    avail = free()
    if avail is None:  # local co-serving requires known headroom
        return bool(gate.cfg.get("activity_files"))
    return avail - need < gate.reserve_gb


def _blocker(job: dict, gate: ServingGate, free=free_memory_gb, cpu=True) -> str | None:
    """Why a pending job may not start now: 'idle' (production busy / not idle long enough), 'mem', or None."""
    if gate.enabled and not job.get("serving_ok") and not gate.may_start():
        return "idle"
    if mem_blocked(job, gate, free):
        return "mem"
    return _cpu_blocker(job, gate) if cpu else None


def _cpu_blocker(job: dict, gate: ServingGate):
    if gate.cpu is None or not requires_quiet(job):
        return None
    now = _now()
    if idle_admit(_jobs(), job, now):
        return None  # an idle GPU has no timed job to protect from host contention
    sample = gate.cpu.sample(now)
    blocked = gate.cpu.blocked(job, sample, now)
    cpu = sample["foreign_cpu_pct"]
    cfg = contention_config(job)
    if not blocked:
        reason = (
            "quiet timeout; running contended"
            if job.get("quiet_timeout")
            else "quiet window satisfied"
        )
    elif cpu is None:
        reason = "CPU sampling unavailable"
    elif busy_foreign_models(sample, cfg):
        reason = foreign_model_reason(busy_foreign_models(sample, cfg)[0])
    elif cpu >= cfg["threshold_pct"]:
        reason = f"foreign CPU {cpu:.1f}% >= {cfg['threshold_pct']:.1f}%"
    else:
        reason = f"quiet window {now - job['quiet_since']:.0f}/{cfg['window_s']:g}s"
    job["quiet_hold_reason"] = reason
    if not blocked:
        job["cpu_admission_sample"] = sample
    _patch_job(
        JOBS / (job["id"] + ".json"),
        **{
            k: job[k]
            for k in (
                "quiet_wait_started",
                "quiet_since",
                "quiet_timeout",
                "quiet_last_poll",
                "quiet_hold_reason",
            )
            if k in job
        },
    )
    return "cpu" if blocked else None


def _filler(jobs, pending, blockers, head, now) -> dict | None:
    """A job to run on the otherwise idle GPU while `head` (a --quiet timing job) waits only for a
    quiet CPU. Needs no quiet CPU itself, passed memory/serving admission, is bounded
    (FILLER_MAX_MIN), shorts first (and then inside the short-lane budget). One at a time: the lane
    is single. Only after the head has waited FILLER_WAIT_S in its current window, so the head gets
    the first quiet slot after every filler."""
    if now - head.get("quiet_wait_started", now) < FILLER_WAIT_S:
        return None
    if head.get("gate"):
        return None  # a --gate verdict job waits for its quiet CPU, not behind a 30-min filler
    cands = [
        j
        for j in pending
        if j is not head
        and blockers.get(j["id"]) is None
        and j.get("priority", 0) >= head.get("priority", 0) - 1
        and not requires_quiet(j)
        and j.get("timeout_s", 1e9) <= FILLER_MAX_MIN * 60
        and j.get("device", "m5") in {"m5", "any"}
    ]
    if not cands:
        return None
    last = {}
    for j in jobs:
        if j.get("started"):
            last[_owner(j)] = max(last.get(_owner(j), 0.0), j["started"])
    cands.sort(
        key=lambda j: (not _lane_short(j), last.get(_owner(j), 0.0), j["submitted"])
    )
    pick = cands[0]
    if _lane_short(pick):
        used, _, allowed = interleave_budget(jobs, now)
        if used >= allowed:
            cands = [j for j in cands if not _lane_short(j)]
            if not cands:
                return None
            pick = cands[0]
        else:
            pick["interleaved"] = True
    pick["filler"] = True
    return pick


def _release_quiet_hold(job: dict, now: float) -> None:
    start = job.get("quiet_hold_started")
    if start is not None:
        job.update(quiet_hold_elapsed_s=max(0.0, now - start), quiet_hold_started=None)
        _patch_job(
            JOBS / f"{job['id']}.json",
            quiet_hold_started=None,
            quiet_hold_elapsed_s=job["quiet_hold_elapsed_s"],
        )


MEM_HOLD_MAX_S = float(os.environ.get("GPUQ_MEM_HOLD_MAX_S", 60))


def _hold_for_memory(jobs: list[dict], blockers: dict, winner, now: float):
    """Head-of-line memory hold on a free lane: a higher-priority job blocked only by memory gets
    up to MEM_HOLD_MAX_S for the previous job's memory to be reclaimed before lower-priority work
    takes the slot (2026-11-11: a p3 60 GB probe waited 90 min while 14 GB p2 jobs started at every
    release, each admitted the instant memory looked short)."""
    head = _pick(
        jobs,
        lambda j: j["id"] in blockers and blockers[j["id"]] in (None, "mem"),
        interleave=False,
    )
    if head is None or blockers.get(head["id"]) != "mem":
        return winner
    if winner is not None and int(winner.get("priority", 0)) >= int(
        head.get("priority", 0)
    ):
        return winner
    started = head.get("mem_hold_started")
    if started is None:
        started = now
        head["mem_hold_started"] = now
        _patch_job(JOBS / f"{head['id']}.json", mem_hold_started=now)
        _dlog("memory hold start", job=head["id"], label=head.get("label"))
    if now - float(started) < MEM_HOLD_MAX_S:
        return None
    # memory stayed short for the whole hold: let one smaller job run, hold again at its release
    head["mem_hold_started"] = None
    _patch_job(JOBS / f"{head['id']}.json", mem_hold_started=None)
    _dlog("memory hold timeout", job=head["id"], label=head.get("label"))
    return winner


def m5_idle_s(jobs: list[dict], now: float) -> float:
    """Seconds the M5 lane has run nothing: 0 while any m5 job runs, else the time since the last one ended (inf: none ever ran)."""
    if any(j.get("state") == "running" and _lane(j) == "m5" for j in jobs):
        return 0.0
    ended = [
        j["ended"]
        for j in jobs
        if j.get("ended") and j.get("started") and _lane(j) == "m5"
    ]
    return now - max(ended) if ended else float("inf")


def idle_admit(jobs: list[dict], job: dict, now: float) -> bool:
    """True for a p<0 backlog job on an M5 that has been idle for IDLE_ADMIT_S: it skips the grace, the active-lines and the quiet holds."""
    return (
        job.get("priority", 0) < 0
        and _lane(job) == "m5"
        and m5_idle_s(jobs, now) >= IDLE_ADMIT_S
    )


def _backlog_grace_hold(jobs: list[dict], job: dict, now: float) -> bool:
    """True while a p<0 job must wait: the M5 lane was released less than BACKLOG_GRACE_S ago.
    Short jobs (bounded by the short timeout) are exempt: the short interleave runs them right after a release."""
    if job.get("priority", 0) >= 0 or _lane(job) != "m5" or not _long(job):
        return False
    if idle_admit(jobs, job, now):
        return False
    ended = [
        j["ended"]
        for j in jobs
        if j.get("ended") and j.get("started") and _lane(j) == "m5"
    ]
    if ended and now - max(ended) < BACKLOG_GRACE_S:
        return True
    # lines are active (a p>=0 job was submitted lately): a long backlog job would block their next jobs
    return any(
        j.get("priority", 0) >= 0
        and _lane(j) == "m5"
        and now - float(j.get("submitted") or 0) < BACKLOG_ACTIVE_S
        for j in jobs
    )


def _admit(jobs: list[dict], gate: ServingGate, preempt=False) -> dict | None:
    """Pick by priority/fairness before CPU admission; a quiet winner owns the slot."""
    pending = [
        j
        for j in jobs
        if j["state"] == "pending"
        and not j.get("cancel")
        and (not preempt or j in _preempting([j]))
    ]
    blocker = _preempt_blocker if preempt else _blocker
    blockers = {j["id"]: blocker(j, gate, cpu=False) for j in pending}
    now = _now()
    winner = _pick(
        jobs,
        lambda j: (
            j["id"] in blockers
            and blockers[j["id"]] is None
            and (preempt or not _backlog_grace_hold(jobs, j, now))
        ),
        interleave=not preempt,
    )
    if not preempt:
        winner = _hold_for_memory(jobs, blockers, winner, now)
    for job in pending:
        if job is not winner:
            _release_quiet_hold(job, now)
        why = blockers[job["id"]]
        if why is None and job is not winner:
            why = "slot"
        if job is winner and gate.cpu is not None and requires_quiet(job):
            if job.get("quiet_hold_started") is None:
                cap = float(os.environ.get("GPUQ_QUIET_HOLD_MAX_S", 300))
                if not math.isfinite(cap) or cap < 0:
                    raise ValueError("invalid GPUQ_QUIET_HOLD_MAX_S")
                job.update(
                    quiet_hold_started=now,
                    quiet_hold_elapsed_s=0.0,
                    quiet_hold_limit_s=min(contention_config(job)["max_wait_s"], cap),
                    quiet_wait_started=now,
                    quiet_since=None,
                    quiet_last_poll=None,
                    quiet_timeout=False,
                )
                _patch_job(
                    JOBS / f"{job['id']}.json",
                    **{k: v for k, v in job.items() if k.startswith("quiet_")},
                )
                _dlog("quiet hold start", job=job["id"], label=job.get("label"))
            why = _cpu_blocker(job, gate)
            if why is None:
                _dlog(
                    "quiet hold end",
                    job=job["id"],
                    hold_s=f"{now - job['quiet_hold_started']:.1f}"
                    if job.get("quiet_hold_started")
                    else "?",
                )
        if job.get("waiting") != why:
            _patch_job(JOBS / f"{job['id']}.json", waiting=why)
        job["waiting"] = why
    if not preempt and winner is not None and winner["waiting"] == "cpu":
        filler = _filler(jobs, pending, blockers, winner, now)
        if filler is not None:
            # The head's hold is released: after the filler it starts a fresh quiet window,
            # and no second filler starts before it has waited FILLER_WAIT_S again.
            _release_quiet_hold(winner, now)
            return filler
    return winner if winner is not None and winner["waiting"] is None else None


def _tree_pgids(root_pid: int) -> set[int]:
    """Process groups of a job's process tree. A server the job starts in its own session
    (``start_new_session``) is outside the job's group, so signalling the group alone left
    it running: a "paused" job's server kept decoding and contended a timed job."""
    groups = {root_pid}
    try:
        rows = [
            tuple(map(int, line.split()))
            for line in subprocess.check_output(
                ["ps", "-axo", "pid=,ppid=,pgid="], text=True, timeout=5
            ).splitlines()
        ]
    except Exception:  # noqa: BLE001
        return groups
    tree = {root_pid}
    while True:
        grown = tree | {pid for pid, ppid, _ in rows if ppid in tree}
        if grown == tree:
            break
        tree = grown
    groups |= {pgid for pid, _, pgid in rows if pid in tree}
    own = os.getpgid(0)
    return {g for g in groups if g > 1 and g != own}


def _group_pids(pgid: int) -> list[int]:
    try:
        out = subprocess.check_output(
            ["ps", "-axo", "pid=,pgid="], text=True, timeout=5
        )
    except Exception:  # noqa: BLE001
        return []
    me = os.getpid()
    return [
        pid
        for pid, g in (
            tuple(map(int, line.split())) for line in out.splitlines() if line.strip()
        )
        if g == pgid and pid != me
    ]


def _sweep_group(pgid: int, grace_s: float = 10.0) -> list[int]:
    """SIGTERM, then SIGKILL, whatever is left in a finished job's process group.

    A shell's background children ignore SIGINT (non-interactive sh), so cancelling `ci-local` killed the shell and
    left its `pytest -n 12` running with PPID 1; the GPUQ_RC reaper missed it (sandboxed env). 2026-11-20: twice
    a cancelled job's pytest overlapped the next Flash-Next load (swap 13 -> 51 GB, one watchdog reset)."""
    if pgid <= 1 or pgid == os.getpgid(0):
        return []
    pids = _group_pids(pgid)
    if not pids:
        return []
    for sig in (signal.SIGCONT, signal.SIGTERM):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, sig)
    end = time.time() + grace_s
    while time.time() < end and _group_pids(pgid):
        time.sleep(0.2)
    if _group_pids(pgid):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, signal.SIGKILL)
    return pids


def _signal_tree(root_pid: int, sig: int, groups: set[int] | None = None) -> set[int]:
    """Signal every process group of the job's tree; returns the groups signalled."""
    groups = _tree_pgids(root_pid) if groups is None else groups
    for g in groups:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(g, sig)
    return groups


class Pauser:
    """SIGSTOP / SIGCONT of one job's process groups (its own and any its children
    started in new sessions), plus the pause-interval log."""

    def __init__(self, job: dict, path: Path) -> None:
        self.job, self.path = job, path
        self.pauses: list[list[float | None]] = [list(p) for p in job.get("pauses", [])]

    @property
    def paused(self) -> bool:
        return bool(self.pauses) and self.pauses[-1][1] is None

    def total(self, now: float) -> float:
        return sum((p[1] if p[1] is not None else now) - p[0] for p in self.pauses)

    def _save(self) -> None:
        self.job["pauses"] = self.pauses
        self.job["paused"] = self.paused
        with job_lock(self.path):
            data = _read(
                self.path
            )  # merge: never clobber a cancel flag the CLI set meanwhile
            data.update(
                pauses=self.pauses,
                paused=self.paused,
                pause_reason=self.job.get("pause_reason"),
            )
            _write(self.path, data)
        _write(LOGS / f"{self.job['id']}.pauses.json", {"pauses": self.pauses})

    def _signal(self, sig: int) -> None:
        pid = self.job.get("pid")
        if pid and pid > 1:  # only ever the job's own process tree
            groups = _tree_pgids(pid) | set(getattr(self, "_stopped", ()))
            _signal_tree(pid, sig, groups)
            # a stopped tree cannot grow, so resume reaches every group the pause stopped
            self._stopped = groups if sig == signal.SIGSTOP else set()

    def pause(self, now: float, reason: str = "serving") -> None:
        self.job["pause_reason"] = reason
        if self.paused:
            self._save()
            return
        self.pauses.append([now, None])
        self._save()  # record first, so a crash leaves a visible open interval
        self._signal(signal.SIGSTOP)

    def resume(self, now: float) -> None:
        if not self.paused:
            return
        self.pauses[-1][1] = now
        self.job["pause_reason"] = None
        self._signal(signal.SIGCONT)
        self._save()

    def stopped(self) -> bool:
        """All known process-group members stopped; unknown state never acknowledges."""
        try:
            import psutil

            pid = self.job["pid"]
            members = [p for p in psutil.process_iter() if os.getpgid(p.pid) == pid]
            return bool(members) and all(
                p.status() in (psutil.STATUS_STOPPED, psutil.STATUS_ZOMBIE)
                for p in members
            )
        except Exception:  # unknown process state fails closed
            return False

    def step(self, gate: ServingGate, serving_ok: bool, now: float) -> None:
        """Stop on production traffic; continue after the idle-resume window."""
        if serving_ok or not gate.enabled:
            self.resume(now)
        elif self.paused:
            if gate.may_resume(now):
                self.resume(now)
        elif gate.busy:
            self.pause(now)
        if self.paused:
            gate.acknowledge(self.stopped())


# ---------------------------------------------------------------- queue


# Aging step. A waiting job at priority >= 0 gains +1 per AGE_S waited, up to the highest priority
# currently waiting (_waiting_top), so a p1 behind a p3 stream reaches p3 after 2 * AGE_S = 60 min and
# then wins on submit time. A stream of p3 jobs (round-robin, short-first, line holding) cannot park
# p1/p2 work for hours (2026-11-17: p1/p2 merge gates and A/A runs waited 2.5-3.7 h). Env: GPUQ_AGE_S.
AGE_S = float(os.environ.get("GPUQ_AGE_S", 30 * 60))


def _waiting_top(pending: list[dict]) -> int:
    """Highest priority among the waiting jobs: the level aging climbs to (ties, then FIFO)."""
    return max((j.get("priority", 0) for j in pending), default=0)


def _is_aged(job: dict, now: float) -> bool:
    """A pending interactive job that has waited at least one AGE_S step."""
    return (
        job.get("state") == "pending"
        and job.get("priority", 0) >= 0
        and now - job.get("submitted", now) >= AGE_S
    )


def _eff_priority(
    job: dict, now: float | None = None, ceiling: int | None = None
) -> int:
    """Effective priority. A pending job at priority >= 0 ages one step per AGE_S waited, up to
    `ceiling` (the queue passes _waiting_top) and never above its lead cap (priority_caps.json).
    Backlog (priority < 0) keeps its one-step lift to 0 after AGE_S, so p-1 work is not starved
    forever by a stream of p0 jobs while deep backlog (p-3) stays behind interactive work."""
    p = job.get("priority", 0)
    if p >= 0 and job.get("state") == "pending":
        t = now or time.time()
        steps = int(max(0.0, t - job.get("submitted", t)) // AGE_S)
        limit = job.get("priority_cap", math.inf)
        if ceiling is not None:
            limit = min(limit, max(p, ceiling))
        return int(min(p + steps, limit))
    if p >= 0 or job.get("state") not in ("pending", "running"):
        return p
    waited = (now or time.time()) - job.get("submitted", now or time.time())
    aged = min(0, p + 1) if waited >= AGE_S else p
    # A lead cap (priority_caps.json) is a ceiling aging never lifts a job over.
    return min(aged, job.get("priority_cap", aged))


def _priority_caps() -> dict[str, int]:
    """Lead policy: $GPUQ_DIR/priority_caps.json maps a label prefix to the highest priority its jobs
    may take ({"bigmoe-": -2}); re-read every loop, so secondary work lines can be demoted without
    restarting workers or resubmitting their jobs."""
    caps = _read(ROOT / "priority_caps.json")
    return {str(k): int(v) for k, v in caps.items() if isinstance(v, (int, float))}


def _cap_priority(job: dict, caps: dict[str, int]) -> dict:
    label = job.get("label") or ""
    capped = [v for k, v in caps.items() if label.startswith(k)]
    if capped:
        job["priority_cap"] = min(capped)
    if capped and job.get("priority", 0) > min(capped):
        job["priority_requested"] = job.get("priority", 0)
        job["priority"] = min(capped)
    return job


# Parsed job files keyed by (mtime_ns, size). Every job write is a rename into JOBS,
# so an unchanged directory mtime means no file changed: the daemon polls every 2 s
# and re-reading ~2000 files each time cost it half a core (counted as foreign CPU
# by quiet timing jobs). A full rescan still happens every JOBS_RESCAN_S.
_JOBS_CACHE: dict = {"dir": None, "key": None, "t": 0.0, "files": {}}
JOBS_RESCAN_S = 30.0


def _job_protos() -> tuple[int, list]:
    """(version, [(prototype dict, raw JSON or None)]) of the parsed job files; the version
    changes only when a file was added, changed or removed."""
    try:
        key = JOBS.stat().st_mtime_ns
    except OSError:
        return -1, []
    c = _JOBS_CACHE
    now = time.monotonic()
    if c["dir"] != str(JOBS) or c["key"] != key or now - c["t"] > JOBS_RESCAN_S:
        files = {} if c["dir"] != str(JOBS) else c["files"]
        fresh = {}
        for p in JOBS.glob("*.json"):
            try:
                st = p.stat()
            except OSError:
                continue
            sig = (st.st_mtime_ns, st.st_size)
            old = files.get(p.name)
            if old is not None and old[0] == sig:
                fresh[p.name] = old
            elif data := _read(p):
                raw = None if data.get("state") in FINAL else json.dumps(data)
                fresh[p.name] = (sig, data, raw)
        if c["dir"] != str(JOBS) or {k: v[0] for k, v in fresh.items()} != {
            k: v[0] for k, v in files.items()
        }:
            c["version"] = c.get("version", 0) + 1
        c.update(dir=str(JOBS), key=key, t=now, files=fresh)
    return c.get("version", 0), [(d, raw) for _, d, raw in c["files"].values()]


def _job_files() -> list[dict]:
    # Callers mutate what they get. Finished jobs (thousands, immutable on disk) are handed out as
    # shallow copies; active ones (few) as fresh parses. Re-parsing every file's JSON on each of
    # the ~4 calls per 2 s poll cost the daemon ~75% of a core (2026-10-09, 5000 jobs / 58 MB).
    return [dict(d) if raw is None else json.loads(raw) for d, raw in _job_protos()[1]]


_SORTED: dict = {"key": None, "rows": []}


def _jobs() -> list[dict]:
    """All jobs, ordered by priority then submission. The ordered, cap-adjusted list is cached
    until a job file or the caps change; callers get copies they may mutate."""
    caps = _priority_caps()
    version, protos = _job_protos()
    key = (str(JOBS), version, tuple(sorted(caps.items())))
    if _SORTED["key"] != key:
        rows = sorted(
            (_cap_priority(dict(d), caps) for d, _ in protos),
            key=lambda j: (-j.get("priority", 0), j["submitted"], j["id"]),
        )
        _SORTED.update(key=key, rows=rows, raw={id(d): raw for d, raw in protos})
    out = []
    for j in _SORTED["rows"]:
        out.append(dict(j) if j.get("state") in FINAL else json.loads(json.dumps(j)))
    return out


def _owner(job: dict) -> str:
    """Fair-share key: the agent worktree (or checkout) the job came from."""
    cwd = job.get("cwd", "")
    owner = job.get("env", {}).get("GPUQ_OWNER")
    if owner:
        return owner
    # Any worktree directory names its line (.claude/worktrees/x, codex/worktrees/x);
    # otherwise every line in an external worktree shared one fairness slot.
    for marker in ("/.claude/worktrees/", "/worktrees/"):
        if marker in cwd:
            return cwd.split(marker, 1)[1].split("/", 1)[0]
    # Sibling worktrees (../Yunshu-wt-hol): 2026-10-06 they all fell back to "main",
    # so one line's 18 queued jobs ran back to back while the others waited 2 h.
    m = re.search(r"/[^/]+-wt-([^/]+)", cwd)
    if m:
        return m.group(1)
    # yv runs from the main checkout or its verify trees for every line: the label's
    # line prefix keeps hol-long and longgap-tree from sharing one turn (2026-10-06).
    line = (job.get("label") or "").split("-", 1)[0]
    return f"main:{line}" if line else "main"


def _lane(job: dict) -> str:
    """The slot a job ran (or would run) on; an `any` job counts as M5."""
    dev = job.get("execution_device") or job.get("device") or "m5"
    return "m3" if dev == "m3" else "m5"


def _lane_short(job: dict) -> bool:
    """Declared short: --short, or a timeout of at most SHORT_MIN minutes."""
    return bool(job.get("short")) or job.get("timeout_s", 1e9) <= SHORT_MIN * 60


def _run_s(j: dict, now: float, lo: float) -> float:
    st = j.get("started")
    if not st:
        return 0.0
    en = j.get("ended") or now
    return max(0.0, min(en, now) - max(st, lo))


def interleave_budget(jobs: list[dict], now: float) -> tuple[float, float, float]:
    """(interleaved seconds used, long-job seconds, allowed seconds) in the rolling window (M5 lane)."""
    lo = now - SHORT_WINDOW_S
    used = long_ = 0.0
    for j in jobs:
        if j.get("device", "m5") == "m3":
            continue
        if j.get("interleaved"):
            used += _run_s(j, now, lo)
        elif not _lane_short(j):
            long_ += _run_s(j, now, lo)
    return used, long_, SHORT_SHARE * long_


def _interleave_choice(jobs, pending, winner, now) -> dict | None:
    """A waiting short job to run before `winner` (a non-short pick), or None.

    Only p>=-1 shorts that waited SHORT_WAIT_S, never right after another interleaved
    short (short, long, short, long), and only while interleaved time stays under
    SHORT_SHARE of the window's long-job time. --gate winners and short winners are
    never displaced; nothing running is preempted (this runs only when the lane is free)."""
    if winner.get("gate") or _lane_short(winner):
        return None
    # A short jumps a long suite of its own or the next priority (a p0 check ahead of a p1 suite),
    # never one two levels above it (2026-11-10: p0 shorts went ahead of the p2 release gate).
    ceiling = winner.get("priority", 0) - 1  # declared, not aged
    cands = [
        j
        for j in pending
        if _lane_short(j)
        and j.get("priority", 0) >= -1
        and j.get("priority", 0) >= ceiling
        and not j.get("gate")
        and now - j.get("submitted", now) >= SHORT_WAIT_S
    ]
    if not cands:
        return None
    started = [j for j in jobs if j.get("started") and j.get("device", "m5") != "m3"]
    if started and max(started, key=lambda j: j["started"]).get("interleaved"):
        return None
    used, _, allowed = interleave_budget(jobs, now)
    if used >= allowed:
        return None
    last = {}
    for j in started:
        last[_owner(j)] = max(last.get(_owner(j), 0.0), j["started"])
    pick = min(cands, key=lambda j: (last.get(_owner(j), 0.0), j["submitted"]))
    pick["interleaved"] = True
    return pick


def _pick(jobs: list[dict], eligible=None, interleave=False) -> dict | None:
    """Highest priority first; within it, the owner that last ran longest ago
    (round-robin across agents), then that owner's oldest job. `eligible` filters
    out jobs the serving gate / memory admission currently blocks."""
    pending = [j for j in jobs if j["state"] == "pending"]
    if eligible is not None:
        pending = [j for j in pending if eligible(j)]
    if not pending:
        return None
    now = time.time()
    pending = _hold_filter(jobs, pending, now)
    if not pending:
        return None
    wt = _waiting_top(pending)
    top = max(_eff_priority(j, now, wt) for j in pending)
    pending = [j for j in pending if _eff_priority(j, now, wt) == top]
    # Turns are per device: an owner's M3 correctness jobs must not push its M5 jobs
    # back (2026-10-06: main's M3 sweeps starved main's yv long run for an hour).
    last: dict[tuple[str, str], float] = {}
    for j in jobs:
        if "started" in j:
            k = (_owner(j), _lane(j))
            last[k] = max(last.get(k, 0.0), j["started"])
    # Short correctness checks (tiny / smoke / dry-run labels) go first within a
    # priority: they take a minute and unblock a worker's next step, while a
    # 27B timing job behind them barely moves.
    # A job that has waited AGE_S wins a tie by submit time (FIFO), ahead of owner rotation: aging
    # exists so an old p1 beats a fresh p1 stream of another owner.
    winner = min(
        pending,
        key=lambda j: (
            not j.get(
                "gate"
            ),  # --gate: a verdict job never waits behind a same-priority backlog
            not _is_aged(j, now),
            j["submitted"] if _is_aged(j, now) else 0.0,
            not _is_short(j),
            last.get((_owner(j), _lane(j)), 0.0),
            j["submitted"],
        ),
    )
    if interleave:
        every = [j for j in jobs if j["state"] == "pending" and not j.get("cancel")]
        if eligible is not None:
            every = [j for j in every if eligible(j)]
        return _interleave_choice(jobs, every, winner, now) or winner
    return winner


def _long(job: dict) -> bool:
    return not (_lane_short(job) or _is_short(job) or job.get("interleaved"))


def _holder(jobs: list[dict], now: float) -> tuple[str, float, float, int] | None:
    """(owner, tenure seconds, seconds since its last long job ended, its priority) of the line holding the M5
    lane: the owner of the latest started long job, its tenure the run time of its unbroken streak."""
    started = sorted(
        (j for j in jobs if j.get("started") and _lane(j) == "m5" and _long(j)),
        key=lambda j: j["started"],
    )
    if not started:
        return None
    owner = _owner(started[-1])
    tenure = 0.0
    for j in reversed(started):
        if _owner(j) != owner:
            break
        tenure += _run_s(j, now, 0.0)
    last = started[-1]
    idle = 0.0 if last.get("state") == "running" else now - (last.get("ended") or now)
    return owner, tenure, idle, last.get("priority", 0)


def _hold_filter(jobs: list[dict], pending: list[dict], now: float) -> list[dict]:
    """Big jobs run line by line: the holding line keeps the lane for its next long job (its suite's
    next cells, or a batch it submits within HOLD_GAP_S), so suites finish one after another instead of
    all advancing a cell at a time (2026-10-20: 374 long jobs switched line 159 times; each line got
    9-27% of its wall span). Other lines' long jobs at or below the holder's priority wait; short jobs,
    gates and higher-priority work do not. After HOLD_MAX_S of tenure a waiting line takes over."""
    held = _holder(jobs, now)
    if held is None:
        return pending
    owner, tenure, idle, last_prio = held
    if tenure >= HOLD_MAX_S:
        return pending
    longs = [
        j
        for j in pending
        if j.get("device", "m5") == "m5" and _long(j) and not j.get("gate")
    ]
    # Tenure counts run time only, so a holder with a deep queue kept other lines out for hours of wall time
    # (2026-11-17: a GLM job waited 2.6 h behind one line's sweep). Another line's job that has waited
    # HOLD_WAIT_MAX_S ends the hold; aging then orders the lane.
    if any(
        _owner(j) != owner and now - j.get("submitted", now) >= HOLD_WAIT_MAX_S
        for j in longs
    ):
        return pending
    wt = _waiting_top(pending)
    mine = [_eff_priority(j, now, wt) for j in longs if _owner(j) == owner]
    if mine:
        ceiling = max(mine)
    elif idle < HOLD_GAP_S:
        ceiling = last_prio
    else:
        return pending
    return [
        j
        for j in pending
        if not (
            j in longs and _owner(j) != owner and _eff_priority(j, now, wt) <= ceiling
        )
    ]


_SHORT = re.compile(r"(^|[-_])(tiny|smoke|dry)([-_]|$)", re.I)


def _is_short(job: dict) -> bool:
    return bool(_SHORT.search(job.get("label") or ""))


def _new_id(label: str) -> str:
    stamp = time.strftime("%m%d-%H%M%S")
    n = 0
    while True:
        jid = f"{stamp}-{n:02d}-{label}"[:80]
        if not (JOBS / f"{jid}.json").exists():
            return jid
        n += 1


def _daemon_running() -> bool:
    ROOT.mkdir(parents=True, exist_ok=True)
    try:
        with open(ROOT / "daemon.lock", "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(f, fcntl.LOCK_UN)
        return False
    except BlockingIOError:
        return True


def _ensure_daemon() -> None:
    if _daemon_running():
        return
    log = open(ROOT / "daemon.log", "a")  # noqa: SIM115 - handed to the daemon process
    subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "_daemon"],
        stdout=log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )


def submit(
    cmd: list[str],
    label: str,
    timeout_min: float,
    priority: int,
    stall_min: float = STALL_S / 60,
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
) -> str:
    # Refused before anything is queued: a label is one token, and an argv element that is several
    # arguments glued together (zsh does not word-split $VAR) fails in 0 s after its queue wait.
    refusals = gpuq_preflight.label_problems(label)
    if not allow_spaced_args:
        refusals += gpuq_preflight.spaced_arg_problems(cmd, os.getcwd())
    if refusals:
        raise ValueError("refused:\n  - " + "\n  - ".join(refusals))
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
        caps = _read(ROOT / "daemon-capabilities.json")
        try:
            lock_pid = (ROOT / "daemon.lock").read_text().strip()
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
        problems = gpuq_preflight.preflight(cmd, os.getcwd(), dict(os.environ))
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
    JOBS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    # Serialize label admission and id allocation across all submitters.
    with open(ROOT / "submit.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if any(
            j.get("label") == label and j.get("state") in ("pending", "running")
            for j in _jobs()
        ):
            raise ValueError(f"duplicate active label: {label}")
        jid = _new_id(label)
        if mem_gb is None:
            mem_gb = 0.0 if serving_ok else DEFAULT_MEM_GB
        timeout_s, timeout_note = gpuq_preflight.learned_timeout(
            label, timeout_min * 60, _jobs()
        )
        if short and timeout_s > SHORT_MIN * 60:
            timeout_s, timeout_note = SHORT_MIN * 60, "capped at the short-lane limit"
        if timeout_note:
            print(f"gpuq: timeout {timeout_note}", file=sys.stderr)
        _write(
            JOBS / f"{jid}.json",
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
                "env": dict(os.environ),
                "timeout_s": timeout_s,
                "timeout_note": timeout_note,
                "stall_s": stall_min * 60,
                "priority": priority,
                "gate": bool(gate),
                "short": bool(short),
                "serving_ok": serving_ok,
                "mem_gb": mem_gb,
                "outputs": [
                    str(Path(p).expanduser().resolve()) for p in (outputs or [])
                ],
                "expect_complete": expect_complete,
                "quiet": quiet,
                "contention_config": cfg,
                "contended": False,
                "submitted": _now(),
                "state": "pending",
            },
        )
    _ensure_daemon()
    _poke_daemon()
    return jid


def _m3_eligible(j: dict) -> bool:
    """Can the laptop lane take this job? Checkpoints it may not copy are refused at submit
    (m3_refused), so an `any` job with one stays on the M5 lane."""
    return bool(
        not j.get("cancel")
        and not j.get("quiet")
        and not j.get("m3_refused")
        and float(j.get("mem_gb", DEFAULT_MEM_GB)) <= 28
    )


def _claim(job: dict, lane: str) -> bool:
    """Atomic reservation shared by the dispatcher and local priority preemption."""
    with CLAIM_LOCK:
        path = JOBS / f"{job['id']}.json"
        current = _read(path)
        if current.get("state") != "pending" or current.get("cancel"):
            return False
        job.update(device=lane, state="running", started=_now(), remote_host=None)
        if lane == "m3":
            from gpuq_remote import config

            job["remote_host"] = config(job["env"])[0]
        _write(path, job)
        return True


def _read_rc(jid: str) -> int | None:
    try:
        return int((LOGS / f"{jid}.rc").read_text().strip())
    except (OSError, ValueError):
        return None


def _preempt_blocker(job: dict, gate: ServingGate, cpu=True) -> str | None:
    """Admission while the stopped low-priority job remains resident.

    Available memory already excludes resident allocations. Unlike ordinary
    serial admission, preemption always checks memory and fails closed if unknown.
    """
    need = _need_gb(job)
    if need > 0:
        available = free_memory_gb()
        if available is None or available - need < gate.reserve_gb:
            return "mem"
    if gate.enabled and not job.get("serving_ok") and not gate.may_start():
        return "idle"
    return _cpu_blocker(job, gate) if cpu else None


def _preempting(jobs: list[dict]) -> list[dict]:
    """Pending jobs allowed to pause a running backlog job. Raw priority, not aged:
    an aged backlog job must never preempt another backlog job (each nested job
    would pause the previous one and start the next, stacking resident jobs)."""
    return [
        j
        for j in jobs
        if j["state"] == "pending" and j.get("priority", 0) >= 0 and not j.get("cancel")
    ]


AGED_SLICE_S = float(os.environ.get("GPUQ_AGED_SLICE_S", 20 * 60))
MEM_RESERVE_S = float(os.environ.get("GPUQ_MEM_RESERVE_S", 30 * 60))
MAX_REQUEUES = int(os.environ.get("GPUQ_MAX_REQUEUES", 3))
PEAK_SAMPLE_S = 5.0
LEARN_WINDOW_S = 48 * 3600


def _footprint_gb(root_pid: int) -> float | None:
    """Physical footprint (GB) of a job's process tree; Metal allocations count here
    but not in RSS. None when it cannot be read."""
    import ctypes

    try:
        rows = [
            tuple(map(int, line.split()))
            for line in subprocess.check_output(
                ["ps", "-axo", "pid=,ppid="], text=True, timeout=5
            ).splitlines()
        ]
        tree = {root_pid}
        while True:
            grown = tree | {pid for pid, ppid in rows if ppid in tree}
            if grown == tree:
                break
            tree = grown
        lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        buf = (ctypes.c_uint64 * 32)()  # rusage_info_v2: phys_footprint is field 9
        total = 0
        for pid in tree:
            if lib.proc_pid_rusage(pid, 2, ctypes.byref(buf)) == 0:
                total += buf[9]
        return total / 1e9
    except Exception:  # noqa: BLE001
        return None


_PEAK_T: dict[str, float] = {}
_LEARNED: dict = {"t": -1e18, "peaks": {}}


def _sample_peak(job: dict, path: Path, pid: int | None, now: float) -> None:
    """Record the job's peak process-tree footprint (``peak_gb``) every PEAK_SAMPLE_S."""
    if not pid or now - _PEAK_T.get(job["id"], 0.0) < PEAK_SAMPLE_S:
        return
    _PEAK_T[job["id"]] = now
    gb = _footprint_gb(pid)
    if gb is not None and gb > job.get("peak_gb", 0.0) + 0.5:
        job["peak_gb"] = round(gb, 1)
        _patch_job(path, peak_gb=job["peak_gb"])


def _family(job: dict) -> str:
    return (job.get("label") or "").split("-", 1)[0]


def _family_peaks(now: float) -> dict[str, float]:
    """Largest peak footprint per label family over LEARN_WINDOW_S (cached 30 s)."""
    if now - _LEARNED["t"] > 30:
        peaks: dict[str, float] = {}
        for j in _jobs():
            fam, gb = _family(j), float(j.get("peak_gb") or 0.0)
            if (
                fam
                and gb
                and now - j.get("ended", j.get("started", 0.0)) < LEARN_WINDOW_S
            ):
                peaks[fam] = max(peaks.get(fam, 0.0), gb)
        _LEARNED.update(t=now, peaks=peaks)
    return _LEARNED["peaks"]


def _need_gb(job: dict) -> float:
    """Memory a job needs: its declaration, raised to the largest peak footprint a
    recent job from the same label family (the worker prefix) actually reached.
    Declarations are often stale (a 27B probe declared 24 GB and used 49)."""
    need = float(job.get("mem_gb", DEFAULT_MEM_GB))
    if need <= 0:
        return need
    return max(need, _family_peaks(_now()).get(_family(job), 0.0))


def _requeue(job: dict, path: Path) -> str:
    """Stop a backlog job (through the cancel path) and queue a fresh copy of it."""
    raw = _read(path)
    keep = [
        "device",
        "requested_device",
        "label",
        "cmd",
        "cwd",
        "env",
        "timeout_s",
        "stall_s",
        "priority",
        "serving_ok",
        "mem_gb",
        "outputs",
        "expect_complete",
        "quiet",
        "contention_config",
    ]
    clone = {k: raw[k] for k in keep if k in raw}
    jid = _new_id(raw.get("label") or "requeued")
    clone.update(
        id=jid,
        remote_host=None,
        rc=None,
        pid=None,
        contended=False,
        submitted=raw.get("submitted", _now()),
        state="pending",
        requeue_of=raw["id"],
        requeues=raw.get("requeues", 0) + 1,
    )
    _write(JOBS / f"{jid}.json", clone)
    note = dict(requeued_as=jid, cancel_reason="memory for p>=0 work")
    job.update(note)
    _patch_job(path, cancel=True, **note)
    return jid


def _last_run_start(pauser: Pauser) -> float:
    resumes = [p[1] for p in pauser.pauses if p[1] is not None]
    return max([pauser.job.get("started") or 0.0, *resumes])


def _priority_step(pauser: Pauser, gate: ServingGate, now: float) -> bool:
    """Run admitted p>=0 work inside a p<=-1 pause; reclaim memory only by requeueing.

    Returns True while priority work still owns the pause. The nested runner
    cannot preempt again (its priority is >=0), so at most two jobs are resident.
    """
    if gate.busy:
        return False  # resident requests outrank every research priority
    # A backlog job that aged into the interactive level (waited AGE_S) gets a
    # guaranteed AGED_SLICE_S of running since it last started or resumed, so it
    # makes progress; after that it yields to p0 work like any backlog job (a long
    # aged job must not hold the GPU for hours while interactive work queues).
    if pauser.job.get("priority", 0) >= 0:
        return False  # only backlog (raw p<=-1) work is ever paused for priority
    if pauser.job.get("interleaved"):
        # An interleaved short job was started instead of the waiting long job and
        # is bounded by the short timeout: pausing it for that same job would leave
        # the GPU idle with the short job resident and the long job not yet admitted.
        return False
    if pauser.job.get("requeued_as"):
        return False  # being stopped for a requeue: the cancel path finishes it
    if _draining():
        return False  # a restart is waiting: start nothing new
    if (
        _eff_priority(pauser.job, now) >= 0
        and not pauser.paused
        and now - _last_run_start(pauser) < AGED_SLICE_S
    ):
        return False
    jobs = [j for j in _jobs() if j.get("device", "m5") in {"m5", "any"}]
    pending = _preempting(jobs)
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
            requires_quiet(pauser.job) and not pauser.paused or long_preemptor
        ) and pauser.job.get("requeues", 0) < MAX_REQUEUES:
            # A timing job measures wall time: once stopped, its numbers are void, and
            # its resident server plus the priority job overcommit memory and swap
            # (two 27B replykv timing runs swapped 1.4-2 GB under gate jobs). Stop it
            # and queue a fresh copy instead of pausing it.
            _requeue(pauser.job, pauser.path)
            return False
        pauser.pause(now, reason="priority")
    if high is not None:
        path = JOBS / f"{high['id']}.json"
        if _claim(high, "m5"):
            _execute(high, path, gate)
        return True
    return (
        bool(pending) and pauser.paused and pauser.job.get("pause_reason") == "priority"
    )


_NOISE = ("gpuq:", "[transformers]", "Traceback", "  File ")


def result_summary(log: Path, lines: int = 3) -> str:
    """The job's last meaningful output lines, stored in its record at the end so its result survives without a reader.

    Workers die on usage limits and the lead's watchdog was once silenced by marking ~11,850 jobs read unread
    (2026-10-25); `watchdog.py backlog` and `gpuq status` show this summary for every finished job nobody has read."""
    try:
        tail = log.read_bytes()[-8000:].decode("utf-8", "replace").splitlines()
    except OSError:
        return ""
    keep = [
        t.strip()
        for t in tail
        if t.strip() and not t.startswith(_NOISE) and " INFO " not in t
    ]
    error = real_error_line(tail)
    body = [x for x in keep[-lines:] if x != error]
    return " | ".join(x[:160] for x in ([error] if error else []) + body)[:480]


def real_error_line(lines: list[str]) -> str:
    """The line that says what failed: the exception line closing the last Traceback, else the
    first FATAL / Error: line. Trailing shell noise (`Killed: 9`) is never this line."""
    last_tb = None
    for i, t in enumerate(lines):
        if t.startswith("Traceback (most recent call last)"):
            for u in lines[i + 1 :]:
                if u.strip() and not u[:1].isspace():
                    last_tb = u.strip()
                    break
    if last_tb:
        return last_tb[:160]
    for t in lines:
        if t.startswith("FATAL") or "Error:" in t:
            return t.strip()[:160]
    return ""


def _run_one(job: dict, path: Path, gate: ServingGate | None = None) -> None:
    gate = gate or ServingGate()
    _release_quiet_hold(job, _now())
    job.update(state="running", started=_now(), pid=None)
    log = open(LOGS / f"{job['id']}.log", "w")  # noqa: SIM115 - closed after the job ends
    pause_file = LOGS / f"{job['id']}.pauses.json"
    _write(pause_file, {"pauses": []})
    monitor = ContentionMonitor(job, path, LOGS, _write, _read)
    monitor.record("start")
    try:
        rc_file = LOGS / f"{job['id']}.rc"
        job_tmp = TMPS / job["id"]
        job_tmp.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(
            [
                "/bin/sh",
                "-c",
                '"$@"; rc=$?; echo $rc > "$GPUQ_RC"; exit $rc',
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
        job.update(state="failed", rc=127, ended=_now())
        monitor.record("end")
        log.write(monitor.summary() + "\n")
        _write(path, job)
        log.close()
        return
    job["pid"] = proc.pid
    job["pauses"] = []
    job["waiting"] = None
    _write(path, job)
    pauser = Pauser(job, path)
    serving_ok = bool(job.get("serving_ok"))
    rc, why = None, None
    last_size, last_growth = -1, _now()
    while rc is None:
        try:
            rc = proc.wait(timeout=min(POLL_S, gate.poll_s) if gate.enabled else POLL_S)
        except subprocess.TimeoutExpired:
            now = _now()
            if gate.enabled:
                gate.poll(now)
            cancelled = bool(_read(path).get("cancel"))
            if cancelled:
                pauser.resume(now)  # a stopped group cannot act on SIGINT
            elif not _priority_step(pauser, gate, now):
                pauser.step(gate, serving_ok, now)
            now = _now()
            monitor.poll(now)
            _sample_peak(job, path, proc.pid, now)
            if pauser.paused:
                continue  # timeouts and stall detection only count active time
            deadline = job["started"] + job["timeout_s"] + pauser.total(now)
            log_path = LOGS / f"{job['id']}.log"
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
    shutil.rmtree(TMPS / job["id"], ignore_errors=True)
    rc_file_rc = _read_rc(job["id"])
    if rc_file_rc is not None:
        rc = rc_file_rc
    elif not why:
        rc = rc if rc not in (None, 0) else None  # no rc file: unknown, not success
    state = why or ("done" if rc == 0 else "failed")
    ended = _now()
    if pauser.paused:  # the job died while stopped: close the interval
        pauser.pauses[-1][1] = ended
        pauser.job["pauses"], pauser.job["paused"] = pauser.pauses, False
    job.update(state=state, rc=rc, ended=ended, paused=False, pause_reason=None)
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
    _write(LOGS / f"{job['id']}.pauses.json", {"pauses": pauser.pauses})
    job["summary"] = result_summary(LOGS / f"{job['id']}.log")
    _write(path, job)
    _stamp_local_outputs(job)


def _stamp_local_outputs(job):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
    from device_evidence import stamp_output
    from gpuq_digest import output_paths

    for output in output_paths(job):
        stamp_output(output, "m5")


def _run_remote(job: dict, path: Path) -> None:
    import gpuq_remote

    job.update(state="running", started=_now(), pid=None, pauses=[], contended=False)
    _write(path, job)
    with open(LOGS / f"{job['id']}.log", "w", buffering=1) as log:
        remote = gpuq_remote.Remote(
            job, path, SimpleNamespace(ROOT=ROOT, _write=_write, _read=_read), log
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
            (LOGS / f"{job['id']}.rc").write_text(str(job["rc"]))
        job.update(state=state, ended=_now(), pid=None)
        log.write(f"gpuq: device=m3 {state} rc={job.get('rc')}\n")
    _write(path, job)
    _write(LOGS / f"{job['id']}.pauses.json", {"pauses": []})


def _adopt_remote(job: dict, path: Path, gate=None) -> None:
    # A lost transport never becomes success; stop the remote group before reuse.
    import gpuq_remote

    with open(LOGS / f"{job['id']}.log", "a") as log:
        remote = gpuq_remote.Remote(
            job, path, SimpleNamespace(ROOT=ROOT, _write=_write, _read=_read), log
        )
        try:
            remote.stop()
        except Exception as exc:
            _write(ROOT / "m3-quarantine.json", {"error": str(exc), "job": job["id"]})
        try:
            remote.collect()
            remote.cleanup()
        except Exception as exc:
            log.write(f"gpuq M3 recovery: {exc}\n")
    job.update(
        state="lost",
        rc=None,
        pid=None,
        ended=_now(),
        adopted=True,
        error="M3 transport interrupted; not completion evidence",
    )
    _write(path, job)


def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _stalled(job: dict, quiet_s: float) -> bool:
    """True when the job's log has not grown for its stall limit (stall_s <= 0 disables)."""
    limit = job.get("stall_s", STALL_S)
    return bool(limit) and limit > 0 and quiet_s > limit


def _stall_note(job: dict) -> str:
    return f"\ngpuq: stalled: no output for {job.get('stall_s', STALL_S) / 60:g} min"


def _adopt(job: dict, path: Path, gate: ServingGate | None = None) -> None:
    gate = gate or ServingGate()
    pid = job.get("pid")
    pauser = Pauser(job, path)
    serving_ok = bool(job.get("serving_ok"))
    monitor = ContentionMonitor(job, path, LOGS, _write, _read)
    last_sample = flag_sample_time(_read(monitor.flag))
    if (
        not job.get("cpu_samples")
        or last_sample is None
        or _now() - last_sample > MAX_POLL_GAP_S
    ):
        job["contended"] = True
        job.setdefault("contention_reasons", []).append("unmonitored_before_adoption")
        monitor.events.append(
            [
                last_sample if last_sample is not None else job.get("started", _now()),
                _now(),
            ]
        )
    monitor.record("adopt")
    why = None
    sigint_at = None
    log_path = LOGS / f"{job['id']}.log"
    last_size, last_growth = -1, _now()
    while _alive(pid):
        now = _now()
        if gate.enabled:
            gate.poll(now)
        cancelled = bool(_read(path).get("cancel"))
        if cancelled:
            pauser.resume(now)
        elif not _priority_step(pauser, gate, now):
            pauser.step(gate, serving_ok, now)
        now = _now()
        monitor.poll(now)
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
        stalled = not why and _stalled(job, now - last_growth)
        if stalled:
            with open(log_path, "a") as lg:
                lg.write(_stall_note(job) + "\n")
        if not why and (cancelled or stalled or (now > deadline and not pauser.paused)):
            why = "cancelled" if cancelled else "stalled" if stalled else "timeout"
            sigint_at = now
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pid, signal.SIGINT)
        elif sigint_at is not None and now - sigint_at > 30:
            # Same escalation as _run_one: a job that ignores SIGINT must not hold the lane.
            sigint_at = now + 10**9
            _signal_tree(pid, signal.SIGKILL)
        time.sleep(min(POLL_S, gate.poll_s) if gate.enabled else POLL_S)
    rc_file = LOGS / f"{job['id']}.rc"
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
    if pauser.paused:
        pauser.pauses[-1][1] = _now()
    reaped = sorted(set(gpuq_preflight.reap(str(rc_file))) | set(_sweep_group(pid)))
    if reaped:
        job["reaped_pids"] = reaped
    job.update(
        state=state,
        rc=rc,
        ended=_now(),
        adopted=True,
        pause_reason=None,
        pauses=pauser.pauses,
        paused=False,
    )
    monitor.record("end")
    with open(LOGS / f"{job['id']}.log", "a") as log:
        log.write("\n" + monitor.summary() + "\n")
    _write(LOGS / f"{job['id']}.pauses.json", {"pauses": pauser.pauses})
    _write(path, job)


WAKE = threading.Event()
ENDING = (
    threading.Event()
)  # a worker is about to exit: the daemon joins it before choosing


def _wake_file() -> Path:
    return ROOT / "wake"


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


def _dlog(event: str, **kw) -> None:
    """One timestamped daemon.log line (epoch seconds with ms), so idle gaps can be attributed."""
    extra = " ".join(f"{k}={v}" for k, v in kw.items())
    print(
        f"{time.strftime('%H:%M:%S')} t={time.time():.3f} {event} {extra}".rstrip(),
        flush=True,
    )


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
        if pid and pid > 1:
            _signal_tree(pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            pauser = Pauser(job, path)
            ended = _now()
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
            _write(LOGS / f"{job['id']}.pauses.json", {"pauses": pauser.pauses})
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


def _cancel_siblings(job: dict) -> list[str]:
    """A failed rep usually fails the same way in its siblings (same label stem,
    submitted within an hour of it): cancel those still pending instead of letting
    each one load the model and fail. The owner resubmits after fixing the cause."""
    if job.get("state") not in ("failed", "stalled"):
        return []
    stem = _stem(job.get("label") or "")
    if not stem or stem == job.get("label"):
        return []
    cancelled = []
    for j in _jobs():
        if (
            j["state"] == "pending"
            and not j.get("cancel")
            and j["id"] != job["id"]
            and _stem(j.get("label") or "") == stem
            and abs(j.get("submitted", 0) - job.get("submitted", 0)) < 3600
        ):
            _patch_job(
                JOBS / f"{j['id']}.json",
                cancel=True,
                cancel_reason=f"sibling {job['id']} {job['state']} rc={job.get('rc')}",
            )
            cancelled.append(j["id"])
    return cancelled


def _draining() -> bool:
    """`gpuq restart` asked the daemon to start no new job until it restarts. The
    flag holds the restarting CLI's pid: a killed CLI must not stop the queue."""
    try:
        pid = int((ROOT / "drain").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return False
    return _alive(pid)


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
        ROOT / "m3-idle.json",
        {"idle_s": idle, "need_s": need, "dispatch": ok, "checked": _now()},
    )
    return ok


def restart(max_wait_s: float = 4 * 3600) -> int:
    """Restart the daemon without touching a timing measurement: stop dispatching,
    wait until no unpaused job is running, then replace the daemon. Restarting under
    a quiet job adds CPU noise to it; a paused backlog job is simply adopted."""
    (ROOT / "drain").write_text(f"{os.getpid()} {_now()}")
    try:
        end = time.monotonic() + max_wait_s
        while True:
            busy = [
                j["id"]
                for j in _jobs()
                if j["state"] == "running"
                and not j.get("paused")
                and _alive(j.get("pid"))
            ]
            if not busy:
                break
            if time.monotonic() > end:
                print(f"gpuq: still running after {max_wait_s:.0f}s: {busy}")
                return 1
            time.sleep(POLL_S)
        try:
            pid = int((ROOT / "daemon.lock").read_text().strip())
        except (OSError, ValueError):
            pid = 0
        if pid and _alive(pid):
            os.kill(pid, signal.SIGTERM)
            while _alive(pid):
                time.sleep(0.1)
    finally:
        (ROOT / "drain").unlink(missing_ok=True)
    _ensure_daemon()
    print("gpuq: daemon restarted")
    return 0


def _adoption_order(jobs: list[dict]) -> list[dict]:
    """Running jobs left by a previous daemon, already-exited ones first: adopting a
    live job blocks until it ends, and a finished job must not look running meanwhile."""
    running = [j for j in jobs if j["state"] == "running"]
    return sorted(running, key=lambda j: (_alive(j.get("pid")), bool(j.get("paused"))))


PAUSE_FILE = ROOT / "console-pause.json"


def _timing_job(job: dict) -> bool:
    """A timing measurement: --quiet, or a '-speed' label. The console must not poll one arm's engine meanwhile."""
    return bool(job.get("quiet")) or "-speed" in (job.get("label") or "")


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
        until = (job.get("started") or _now()) + float(job.get("timeout_s") or 0)
        data = {"pause": True, "until": until, "reason": job.get("label") or job["id"]}
        if _read(path) != data:
            _write(path, data)
    except OSError:
        pass


def daemon() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = open(ROOT / "daemon.lock", "a")  # noqa: SIM115 - held for the daemon's lifetime
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    lock.seek(0)
    lock.truncate()
    lock.write(str(os.getpid()))
    lock.flush()
    _write(
        ROOT / "daemon-capabilities.json", {"pid": os.getpid(), "devices": ["m5", "m3"]}
    )
    sync_console_pause(
        _jobs()
    )  # a stale file from a dead daemon goes before anything runs
    idle_since = _now()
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
        sync_console_pause(_jobs())
        if not adopted:
            by_lane: dict[str, list[dict]] = {}
            for j in _adoption_order(_jobs()):
                by_lane.setdefault(j.get("device", "m5"), []).append(j)

            def adopt_lane(lane, rows):
                target = _adopt_remote if lane == "m3" else _adopt
                for row in rows:
                    target(row, JOBS / f"{row['id']}.json", gate)
                    state = _read(JOBS / f"{row['id']}.json").get("state")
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
        workers = {lane: t for lane, t in workers.items() if t.is_alive()}
        if gate.cpu is not None and "m5" in workers:
            # Keep the quiet-window sampler running while a job holds the lane (carry-over); an
            # idle lane is sampled by admission itself.
            running = next(
                (
                    j.get("pid")
                    for j in _jobs()
                    if j["state"] == "running"
                    and j.get("device", "m5") == "m5"
                    and j.get("pid")
                    and not j.get("paused")
                ),
                None,
            )
            gate.cpu.observe(_now(), running)
        if gate.enabled and "m5" not in workers:
            gate.poll()
            gate.acknowledge(True)
        for j in _jobs():
            if j["state"] == "pending" and j.get("cancel"):
                _release_quiet_hold(j, _now())
                _patch_job(JOBS / f"{j['id']}.json", state="cancelled", ended=_now())
        # Reserve/mark each winner before evaluating the next lane (any runs once).
        for lane in ("m5", "m3"):
            if (
                lane in workers
                or lane == "m3"
                and (ROOT / "m3-quarantine.json").exists()
                or _draining()
            ):
                continue
            if lane == "m3" and not _m3_owner_idle():
                continue
            jobs = _jobs()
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
            path = JOBS / f"{job['id']}.json"
            worker = threading.Thread(
                target=lane_work, args=(_execute, job, path, gate)
            )
            workers[lane] = worker
            worker.start()
            worker.join(timeout=0.001)
            if errors:
                raise errors[0]
        if workers or any(j["state"] == "pending" for j in _jobs()):
            idle_since = _now()
        elif _now() - idle_since > IDLE_EXIT_S:
            return
        wake_seen = _wake_wait(POLL_S, wake_seen)


def _patch_job(path: Path, **kw) -> None:
    with job_lock(path):
        data = _read(path)
        if data:
            data.update(kw)
            _write(path, data)


def _reprioritize(path: Path, priority: int) -> bool:
    """Set a still-pending job's priority; False when it has started, finished or was cancelled."""
    with job_lock(path):
        data = _read(path)
        if not data or data.get("state") != "pending" or data.get("cancel"):
            return False
        data["priority"] = priority
        data["priority_requested"] = priority
        _write(path, data)
        return True


FINAL = {"done", "failed", "timeout", "stalled", "cancelled", "lost"}


def _output_issues(job: dict) -> list[str]:
    # Keep standalone execution and importlib-based tests on the same validator.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from gpuq_digest import output_issues  # noqa: PLC0415

    return output_issues(job)


def wait(ids: list[str], max_seconds: float | None = None) -> int:
    deadline = None if max_seconds is None else time.monotonic() + max_seconds
    while True:
        jobs = [(jid, _read(JOBS / f"{jid}.json")) for jid in ids]
        pending = any(j and j.get("state") not in FINAL for _, j in jobs)
        if not pending or (deadline is not None and time.monotonic() >= deadline):
            break
        delay = POLL_S * 2
        if deadline is not None:
            delay = min(delay, max(0.0, deadline - time.monotonic()))
        time.sleep(delay)
    bad = False
    contended = False
    for jid, j in jobs:
        issues = _output_issues(j) if j else ["job not found"]
        state = j.get("state", "missing")
        print(
            f"{jid}: {display_state(j) if j else state} rc={j.get('rc')} device={j.get('device', 'm5')} missing_outputs={json.dumps(issues)} "
            f"log={LOGS / (jid + '.log')}"
        )
        contended = contended or (bool(j.get("contended")) and requires_quiet(j))
        bad = (
            bad
            or not j
            or (
                state in FINAL and (state != "done" or j.get("rc") != 0 or bool(issues))
            )
        )
    if pending:
        unfinished = [jid for jid, j in jobs if j and j.get("state") not in FINAL]
        print(
            f"gpuq: --max-seconds elapsed with {len(unfinished)} job(s) unfinished: {' '.join(unfinished)}",
            file=sys.stderr,
        )
    # An unfinished job takes precedence: callers must keep waiting even if a peer failed.
    return 2 if pending else (1 if bad else (3 if contended else 0))


def display_state(j: dict) -> str:
    """State column: running jobs may be 'paused'; pending ones 'wait-idle' / 'wait-mem'."""
    if j["state"] == "running" and j.get("paused"):
        return "paused"
    if j["state"] == "pending" and j.get("waiting"):
        return f"wait-{j['waiting']}"
    if j["state"] == "done" and j.get("contended"):
        return "contended"
    return j["state"]


def stats(hours: float = 24.0) -> None:
    """GPU use per line over the last ``hours``: active minutes, how many jobs ended
    without a usable result (failed / timeout / stalled / lost / contended timing)
    and the minutes they burned. The number to drive down."""
    now = _now()
    lines: dict[str, list[float]] = {}
    for j in _jobs():
        st, en = j.get("started"), j.get("ended")
        if not st or not en or now - en > hours * 3600:
            continue
        paused = sum((b or en) - a for a, b in j.get("pauses") or [])
        mins = max(0.0, en - st - paused) / 60
        bad = j["state"] in ("failed", "timeout", "stalled", "lost") or bool(
            j["state"] == "done" and j.get("contended") and requires_quiet(j)
        )
        row = lines.setdefault((j.get("label") or "?").split("-")[0], [0, 0, 0.0, 0.0])
        row[0] += 1
        row[1] += bad
        row[2] += mins
        row[3] += mins if bad else 0.0
    total = [sum(r[i] for r in lines.values()) for i in range(4)]
    inter = sum(
        _run_s(j, now, now - hours * 3600) for j in _jobs() if j.get("interleaved")
    )
    print(f"short-lane interleaved: {inter / 60:.1f} min")
    print(
        f"last {hours:g} h: {total[0]:.0f} jobs, {total[2]:.0f} GPU min, "
        f"{total[3]:.0f} min wasted ({100 * total[3] / max(total[2], 1):.1f}%)"
    )
    for name, (n, b, m, w) in sorted(lines.items(), key=lambda kv: -kv[1][3]):
        print(
            f"  {name:14} jobs={n:3.0f} bad={b:3.0f} gpu={m:6.1f} min wasted={w:6.1f} min"
        )


def status() -> None:
    now = _now()
    rows = _jobs()
    active = [j for j in rows if j["state"] in ("pending", "running")]
    recent = [
        j for j in rows if j["state"] in FINAL and now - j.get("ended", 0) < 6 * 3600
    ]
    daemon_up = _daemon_running()
    print(f"daemon: {'up' if daemon_up else 'down'}")
    if not daemon_up:
        print("daemon is down: run `gpuq restart` (or submit a job) to start it")
    if _draining():
        print("draining: a restart waits for the running job; nothing new starts")
    idle = _read(ROOT / "m3-idle.json") if (ROOT / "m3-idle.json").exists() else {}
    if (
        idle
        and not idle.get("dispatch")
        and any(j.get("device") == "m3" for j in active)
    ):
        print(
            f"m3: waiting for the laptop to be idle {idle.get('need_s', 0):.0f}s "
            f"(idle {idle.get('idle_s')}s at the last probe)"
        )
    cfg = load_serving_config()
    if cfg.get("urls"):
        print(f"serving gate: {', '.join(cfg['urls'])}")
    pending = [j for j in active if j["state"] == "pending"]
    running = [j for j in active if j["state"] == "running"]
    if pending and not any(not j.get("paused") for j in running):
        reasons = []
        if not daemon_up:
            reasons.append("daemon down")
        if any(j.get("paused") for j in running):
            reasons.append(
                "pause: "
                + ", ".join(
                    f"{j['id']} ({j.get('pause_reason') or 'serving'})" for j in running
                )
            )
        for j in pending:
            why = j.get("waiting")
            explanation = {
                "mem": "memory admission (free memory minus job need is below reserve, or unknown during preemption)",
                "idle": "serving (busy or idle-start window)",
                "pause": "pause",
                "cpu": "CPU contention (waiting for continuous quiet window)",
            }.get(why)
            if explanation:
                reasons.append(f"{j['id']}: {explanation}")
        print(
            "idle: "
            + "; ".join(reasons or ["awaiting daemon scheduling/admission poll"])
        )
    used, long_, allowed = interleave_budget(rows, now)
    shorts = [j["id"] for j in pending if _lane_short(j)]
    print(
        f"short lane (<= {SHORT_MIN:g} min): interleave budget {used / 60:.1f}/{allowed / 60:.1f} min "
        f"({SHORT_SHARE:.0%} of {long_ / 60:.0f} long min in 2 h); pending short: {len(shorts)}"
    )
    for j in active + recent[-15:]:
        t0 = j.get("started", j["submitted"])
        age = (j.get("ended") or now) - t0
        np = len(j.get("pauses", []))
        extra = f"  pauses={np}" if np else ""
        if j.get("peak_gb"):
            extra += f"  peak={j['peak_gb']:g}G/{float(j.get('mem_gb') or 0):g}G"
        if requires_quiet(j):
            start = j.get("quiet_hold_started")
            held = (
                max(0.0, now - start)
                if start is not None
                else j.get("quiet_hold_elapsed_s", 0)
            )
            limit = j.get(
                "quiet_hold_limit_s",
                min(
                    contention_config(j)["max_wait_s"],
                    float(os.environ.get("GPUQ_QUIET_HOLD_MAX_S", 300)),
                ),
            )
            reason = (
                j.get("quiet_hold_reason")
                if start is not None or j["state"] != "pending"
                else j.get("waiting") or "GPU priority/fairness"
            )
            extra += f"  held={held:.0f}/{limit:g}s ({reason})"
        if _lane_short(j):
            extra += "  short" + (" interleaved" if j.get("interleaved") else "")
        print(
            f"{display_state(j):>9}  device={j.get('device', 'm5')}  {age:6.0f}s  p{j.get('priority', 0)}  {j['id']}{extra}"
        )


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
            "--timeout", type=float, default=20.0, help="minutes (default 20)"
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
            default=STALL_S / 60,
            help="minutes without log output before the job is killed as stalled (default 10; 0 disables)",
        )
        p.add_argument(
            "--serving-ok",
            action="store_true",
            help="bypass the production-idle gate and serving pauses (CPU-only jobs)",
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
    sub.add_parser("restart")
    sub.add_parser("stats").add_argument("--hours", type=float, default=24.0)
    sub.add_parser("log").add_argument("id")
    sub.add_parser("cancel").add_argument("id")
    rp = sub.add_parser("reprioritize")
    rp.add_argument("id")
    rp.add_argument("priority", type=int)
    sub.add_parser("_daemon")
    sub.add_parser("digest", add_help=False)  # flags handled by gpuq_digest.py
    sub.add_parser("report", add_help=False)  # flags handled by gpuq_report.py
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
            )
        except ValueError as e:
            print(f"gpuq: {e}", file=sys.stderr)
            return 1
        print(jid, flush=True)
        return wait([jid]) if a.op == "run" else 0
    if a.op == "wait":
        if a.max_seconds is not None and a.max_seconds < 0:
            ap.error("--max-seconds must be nonnegative")
        return wait(a.ids, a.max_seconds)
    if a.op == "status":
        status()
    elif a.op == "log":
        path = LOGS / f"{a.id}.log"
        if path.exists():
            sys.stdout.write(path.read_text())
        else:
            # A pending job has no log yet; say so instead of raising FileNotFoundError.
            state = _read(JOBS / f"{a.id}.json").get("state", "unknown")
            print(f"no log yet (job {state})")
    elif a.op == "stats":
        stats(a.hours)
    elif a.op == "restart":
        sys.exit(restart())
    elif a.op == "cancel":
        path = JOBS / f"{a.id}.json"
        _patch_job(path, cancel=True)
    elif a.op == "reprioritize":
        # only queued work moves; a job that already started keeps the priority it ran with
        if not _reprioritize(JOBS / f"{a.id}.json", a.priority):
            print(f"gpuq: {a.id} is not pending", file=sys.stderr)
            return 1
    elif a.op == "_daemon":
        # A daemon started from a background shell job inherits SIGINT ignored,
        # and so would every job: timeouts and cancels (SIGINT first) would then
        # wait 30 s for the SIGKILL fallback. Jobs inherit the default instead.
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        daemon()
    return 0


if __name__ == "__main__":
    sys.exit(main())
