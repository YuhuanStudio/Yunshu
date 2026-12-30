"""GPU queue scheduling policy: admission (memory, CPU, serving gates), priority aging, line holding, short-job interleave, the filler and the claim."""

from __future__ import annotations

import contextlib
import math
import os
import re
import shlex
import subprocess
import sys
import threading
from pathlib import Path

import gpuq_overrun
from gpuq_contention import (
    busy_foreign_models,
    contention_config,
    foreign_model_reason,
    job_lock,
    requires_quiet,
)
from gpuq_jobs import (
    DEFAULT_MEM_GB,
    FINAL,
    WINDOW_PRIORITY,
    _archived,
    _is_short,
    _jobs,
    _lane,
    _lane_short,
    _long,
    _owner,
    _patch_job,
    _run_s,
    arg_key,
    serving_ok,
)
from gpuq_lease import ledger_of
from gpuq_process import start_block
from gpuq_serving import ServingGate, free_memory_gb, timing_job
from gpuq_state import _dlog, _read, _write, clock, job_path, paths

CLAIM_LOCK = threading.Lock()

SHORT_WAIT_S = float(os.environ.get("GPUQ_SHORT_WAIT_S", 5 * 60))

SHORT_SHARE = float(os.environ.get("GPUQ_SHORT_SHARE", 0.15))

SHORT_WINDOW_S = 2 * 3600

# Line holding (see _hold_filter): the line running long jobs keeps the M5 lane while it has more, waits
# HOLD_GAP_S for its next batch, and yields after HOLD_MAX_S of tenure. Env: GPUQ_HOLD_GAP_S, GPUQ_HOLD_MAX_S.
# 30 s: a chain only needs the time to submit its next job (the idle-gap analysis found the old 120 s
# left the GPU idle ~54 min/week while another line's job waited).
HOLD_GAP_S = float(os.environ.get("GPUQ_HOLD_GAP_S", 30))

HOLD_MAX_S = float(os.environ.get("GPUQ_HOLD_MAX_S", 3600))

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


def _admit_gb(job: dict, reserve_gb: float) -> float:
    """The memory admission asks for: planned again now (``_need_gb``), because the peaks known at submit may since have been corrected or
    joined by new ones; a declaration above the budget stays as declared."""
    return _need_gb(job)


def mem_blocked(job: dict, gate: ServingGate, free=free_memory_gb) -> bool:
    """True when starting `job` would leave less than the production reserve free.

    Only active with a serving config (or an explicit reserve_gb); otherwise the queue is unchanged."""
    if not gate.enabled and "reserve_gb" not in gate.cfg:
        return False
    need = _admit_gb(job, gate.reserve_gb)
    if need <= 0:
        return False
    avail = free()
    if avail is None:  # local co-serving requires known headroom
        return bool(gate.cfg.get("activity_files"))
    return avail - need < gate.reserve_gb


def _blocker(job: dict, gate: ServingGate, free=free_memory_gb, cpu=True) -> str | None:
    """Why a pending job may not start now: 'idle' (production busy / not idle long enough), 'mem', or None."""
    if (ledger := ledger_of(gate)) is not None:
        why = ledger.blocker(job, _admit_gb(job, gate.reserve_gb))
        return why or (_cpu_blocker(job, gate) if cpu else None)
    if (
        gate.enabled
        and not serving_ok(job)
        and not gate.may_start(strict=timing_job(job))
    ):
        return "idle"
    if mem_blocked(job, gate, free):
        return "mem"
    return _cpu_blocker(job, gate) if cpu else None


def _cpu_blocker(job: dict, gate: ServingGate):
    if gate.cpu is None or not requires_quiet(job):
        return None
    now = clock.now()
    # no idle-admission shortcut here: a --quiet job is a timing job, and admitting it past the quiet window let it run beside foreign
    # CPU load with no quiet_hold_reason / admission sample on record (revmerge3). It still skips the grace and the active-lines hold.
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
    if blocked:
        job["quiet_last_blocker"] = (
            reason  # what held it last: the interfering process, for the deferral note
        )
    if not blocked:
        job["cpu_admission_sample"] = sample
    _patch_job(
        paths.jobs / (job["id"] + ".json"),
        **{
            k: job[k]
            for k in (
                "quiet_wait_started",
                "quiet_since",
                "quiet_timeout",
                "quiet_last_poll",
                "quiet_hold_reason",
                "quiet_last_blocker",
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
            paths.jobs / f"{job['id']}.json",
            quiet_hold_started=None,
            quiet_hold_elapsed_s=job["quiet_hold_elapsed_s"],
        )


MEM_HOLD_MAX_S = float(os.environ.get("GPUQ_MEM_HOLD_MAX_S", 60))


def _hold_for_memory(
    jobs: list[dict], blockers: dict, winner, now: float, capacity_gb=None
):
    """Head-of-line memory hold on a free lane: a higher-priority job blocked only by memory gets
    up to MEM_HOLD_MAX_S for the previous job's memory to be reclaimed before lower-priority work
    takes the slot (2026-11-11: a p3 60 GB probe waited 90 min while 14 GB p2 jobs started at every
    release, each admitted the instant memory looked short)."""
    head = _pick(
        jobs,
        lambda j: (
            j["id"] in blockers
            and blockers[j["id"]] in (None, "mem")
            # A window must unload production for a job beyond this capacity;
            # buffers returned by the previous job cannot make it fit.
            and (
                blockers[j["id"]] is None
                or capacity_gb is None
                or _need_gb(j) <= capacity_gb
            )
        ),
        interleave=False,
    )
    if head is None or blockers.get(head["id"]) != "mem":
        return winner
    if winner is not None and int(winner.get("priority", 0)) >= int(
        head.get("priority", 0)
    ):
        return winner
    release = max(
        (
            float(j["ended"])
            for j in jobs
            if j.get("started")
            and j.get("ended") is not None
            and _lane(j) == _lane(head)
        ),
        default=0.0,
    )
    return _memory_hold(head, winner, now, release=release)


def _memory_hold(head: dict, winner, now: float, *, release: float | None = None):
    """None while ``head`` still waits for the last job's memory to come back (MEM_HOLD_MAX_S), then ``winner``."""
    if release is not None:
        previous = head.get("mem_hold_release")
        if previous is not None and release <= previous:
            if head.get("mem_hold_started") is None:
                return winner  # exhausted, even if no winner fitted at timeout
        else:
            head.update(mem_hold_release=release, mem_hold_started=None)
    started = head.get("mem_hold_started")
    if started is None:
        started = now
        head["mem_hold_started"] = now
        stamp = {"mem_hold_started": now}
        if release is not None:
            stamp["mem_hold_release"] = release
        _patch_job(paths.jobs / f"{head['id']}.json", **stamp)
        _dlog("memory hold start", job=head["id"], label=head.get("label"))
    if now - float(started) < MEM_HOLD_MAX_S:
        return None
    # Memory stayed short for the whole hold. Keep the release stamp: a timeout
    # with no winner must not buy another hold on the next daemon tick.
    head["mem_hold_started"] = None
    _patch_job(paths.jobs / f"{head['id']}.json", mem_hold_started=None)
    _dlog(
        "memory hold timeout",
        job=head["id"],
        label=head.get("label"),
        winner=winner["id"] if winner is not None else None,
    )
    return winner


# Drain reservation (2026-11-25: BIGMOE whole-machine jobs, ~110 GB at p1, waited ~8 h and never started; aging reaches the waiting top
# and no further, and a job that does not fit never finds the slot free while smaller jobs keep being admitted). A pending job blocked by
# memory that has waited RESERVE_S gets a drain reservation on its lane: no new admission there (any priority, the starvation admission
# and the short interleave included) until it fits; running jobs finish normally and are never preempted for it. Bounded like aging:
# it lasts at most RESERVE_MAX_S, and a lane gets one reservation per RESERVE_WINDOW_S (counted from when the last one started, so it
# survives a daemon restart), so a job that can never fit cannot park the lane. Env: GPUQ_RESERVE_S, GPUQ_RESERVE_MAX_S, GPUQ_RESERVE_WINDOW_S.
RESERVE_S = float(os.environ.get("GPUQ_RESERVE_S", 2 * 3600))
RESERVE_MAX_S = float(os.environ.get("GPUQ_RESERVE_MAX_S", 3 * 3600))
RESERVE_WINDOW_S = float(os.environ.get("GPUQ_RESERVE_WINDOW_S", 12 * 3600))
RESERVE_MIN_GB = float(
    os.environ.get("GPUQ_RESERVE_MIN_GB", 60)
)  # only a whole-machine job reserves; ordinary waiting stays priority-ordered


# speed_window.sh raises its jobs first, then drains and unloads production, and gives up when none started in START_S (600 s).
WINDOW_OPENING_S = float(os.environ.get("GPUQ_WINDOW_OPENING_S", 600))


# Inside a window a job of the owner's priority >= 0 counts as new work for this long; older ones are backlog.
WINDOW_FRESH_S = float(os.environ.get("GPUQ_WINDOW_FRESH_S", 12 * 3600))


_FIRST_WARNED: dict = {}


def window_first(cfg: dict) -> list[str]:
    """Job ids a window must run before anything else, in this order: one per line in the file ``window_first`` of serving.json names
    (default $GPUQ_DIR/WINDOW_FIRST). Read at every admission, so a line added while the window is open counts at the next job."""
    path = Path(str(cfg.get("window_first") or paths.root / "WINDOW_FIRST"))
    try:
        raw = path.expanduser().read_bytes()
    except (OSError, ValueError, RuntimeError):
        return []
    # a damaged byte costs its line, never the daemon (this runs at every admission); said once per content
    text = raw.decode("utf-8", errors="replace")
    if "\ufffd" in text and _FIRST_WARNED.get("raw") != raw:
        _FIRST_WARNED["raw"] = raw
        print(
            f"gpuq: {path} is not UTF-8: the damaged ids are ignored",
            file=sys.stderr,
            flush=True,
        )
    ids = [w[0] for line in text.splitlines() if (w := line.split("#")[0].split())]
    return list(dict.fromkeys(ids))  # listed twice: the first place counts


def unknown_first(cfg: dict) -> list[str]:
    """Ids of the list the queue has no record of (a typing mistake would otherwise be skipped without a word)."""
    return [
        i
        for i in window_first(cfg)
        if "/" in i or "\ufffd" in i or not job_path(i).exists()
    ]


# After this many picks of new work in a window one of the backlog runs, the oldest that fits: a job that needs the whole machine can only
# run in a window, and new work can arrive without end. The WINDOW_FIRST list is the lead's own order and is not counted.
WINDOW_NEW_PICKS = int(os.environ.get("GPUQ_WINDOW_NEW_PICKS", 3))


def _backlog_turn(jobs: list[dict]) -> bool:
    ran = [j for j in jobs if j.get("window_group") in (1, 2) and j.get("started")]
    ran.sort(key=lambda j: j["started"])
    ran = ran[-WINDOW_NEW_PICKS:]
    return len(ran) == WINDOW_NEW_PICKS and all(j["window_group"] == 1 for j in ran)


def _window_rank(jobs: list[dict], first: list[str], now: float):
    """Sort key of the pending jobs of an open window: the WINDOW_FIRST list in its order, then new work (the owner's priority >= 0,
    submitted within WINDOW_FRESH_S), then the backlog. 2026-12-23: every raised job counted as p9, so quality jobs of the day before
    ran for 20 minutes while the listed jobs and new p0 jobs waited."""
    place = {jid: i for i, jid in enumerate(first)}
    last: dict[str, float] = {}
    for j in jobs:
        if j.get("started") and _lane(j) == "m5":
            last[_owner(j)] = max(last.get(_owner(j), 0.0), j["started"])

    def rank(j: dict) -> tuple:
        if j["id"] in place:
            return (0, place[j["id"]])
        own = int(j.get("own_priority", j.get("priority", 0)))
        new = own >= 0 and now - j.get("submitted", now) < WINDOW_FRESH_S
        # inside a group as outside a window: priority, verdict jobs, short checks, the owner that ran longest ago, age
        return (1 if new else 2, -own, not j.get("gate"), not _is_short(j), last.get(_owner(j), 0.0), j.get("submitted", 0))  # fmt: skip

    return rank


def _window_pick(jobs: list[dict], blockers: dict, first: list[str], now: float):
    """The next job of an open window. Its head may wait MEM_HOLD_MAX_S for memory; then the next one that fits runs."""
    ready = [
        j
        for j in jobs
        if blockers.get(j["id"], "-") in (None, "mem") and _lane(j) == "m5"
    ]
    rank = _window_rank(jobs, first, now)
    ready.sort(key=rank)
    if not ready:
        return None
    for j in ready:
        j["window_group"] = rank(j)[0]  # stays in the record of the one that starts
    fits = [j for j in ready if blockers[j["id"]] is None]
    old = [j for j in fits if j["window_group"] == 2]
    if old and ready[0]["window_group"] == 1 and _backlog_turn(jobs):
        return min(old, key=lambda j: j.get("submitted", 0))
    winner = fits[0] if fits else None
    # the first job in order that did not wait for memory in the last hour: one that does not fit must not idle the GPU before every pick
    head = next((j for j in ready if blockers[j["id"]] is None or now - (j.get("mem_hold_gave_up") or -1e18) > 3600), None)  # fmt: skip
    if head is not None and blockers[head["id"]] == "mem":
        winner = _memory_hold(head, winner, now)
        if head.get("mem_hold_started") is None:
            head["mem_hold_gave_up"] = now
            _patch_job(paths.jobs / f"{head['id']}.json", mem_hold_gave_up=now)
    return winner


def _mark_window(
    jobs: list[dict], gate: ServingGate, now: float, first: list[str] = ()
) -> None:
    """Mark the pending jobs a speed window is open for (``in_window``): window priority on the M5 lane, and either raised (or
    submitted) within WINDOW_OPENING_S or production is off right now. A p9 job that merely waits outside a window is an
    ordinary high-priority job (review H29 C: it switched the admission of long-waiting jobs off for hours)."""
    # the list orders an open window, it does not open one: a listed low job beat every waiting p0 job whenever
    # production happened to be down (12-24)
    opened = any(
        int(j.get("priority", 0)) >= WINDOW_PRIORITY
        and _lane(j) == "m5"
        and j.get("state") in ("pending", "running")
        and not j.get("cancel")
        for j in jobs
    )
    for j in jobs:
        if (
            j.get("state") == "pending"
            and not j.get("cancel")
            and _lane(j) == "m5"
            and (int(j.get("priority", 0)) >= WINDOW_PRIORITY or j["id"] in first)
        ):
            if int(j.get("priority", 0)) < WINDOW_PRIORITY:
                j["in_window"] = opened and gate.production_off(now)
                continue
            raised = float(j.get("raised") or j.get("submitted") or 0)
            j["in_window"] = now - raised < WINDOW_OPENING_S or gate.production_off(now)


def window_waiting(jobs: list[dict]) -> bool:
    """A job of an open speed window waits for the M5 lane, for whatever reason (its memory may still be settling). Production is
    paused for it, so no bounded favour to waiting jobs (drain reservation, aged admission, quiet deferral) may take the lane."""
    return any(j.get("in_window") and j.get("state") == "pending" for j in jobs)


def _drain_reservation(jobs: list[dict], blockers: dict, winner, now: float):
    """(winner, lanes): ``winner`` unless a drain reservation holds its lane (then None), and the lanes under reservation; starts / expires reservations."""
    # blocked by memory, or admissible but outranked / held (the BIGMOE jobs showed "slot", not "mem": the lane never went to them)
    pending = [
        j
        for j in jobs
        if j.get("state") == "pending"
        and not j.get("cancel")
        and j["id"] in blockers
        and blockers[j["id"]] in (None, "mem")
        and _need_gb(j) >= RESERVE_MIN_GB
    ]
    if window_waiting(jobs):
        # Only the window's own jobs may hold or start a reservation now. 2026-12-22: a p-3 job of 70 GB that had waited 2 h fitted
        # the moment production was unloaded and took the first slot of the window; the others keep their stamp and their turn.
        pending = [j for j in pending if _lane(j) != "m5" or j.get("in_window")]
    reserved = {}
    for j in (
        pending
    ):  # an active reservation (kept across daemon restarts by the stamp on the job)
        t = j.get("reserve_started")
        if t is not None and now - float(t) < RESERVE_MAX_S:
            reserved.setdefault(_lane(j), j)
    for j in pending:
        t = j.get("reserve_started")
        if (
            t is not None
            and now - float(t) >= RESERVE_MAX_S
            and not j.get("reserve_ended")
        ):
            j["reserve_ended"] = now
            _patch_job(paths.jobs / f"{j['id']}.json", reserve_ended=now)
            _dlog("drain reservation expired", job=j["id"], label=j.get("label"))
    for j in sorted(
        pending,
        key=lambda x: (float(x.get("submitted", now)), -int(x.get("priority", 0))),
    ):
        lane = _lane(j)
        if (
            lane in reserved
            or now - float(j.get("submitted", now)) < RESERVE_S
            or (j.get("reserve_started") is not None and not j.get("reserve_ended"))
        ):
            continue
        if any(
            o.get("reserve_started") is not None
            and _lane(o) == lane
            and now - float(o["reserve_started"]) < RESERVE_WINDOW_S
            for o in jobs
        ):
            continue  # this lane has had its reservation for the window
        j.update(reserve_started=now, reserve_ended=None)
        _patch_job(
            paths.jobs / f"{j['id']}.json", reserve_started=now, reserve_ended=None
        )
        _dlog(
            "drain reservation start",
            job=j["id"],
            label=j.get("label"),
            mem_gb=j.get("mem_gb"),
        )
        reserved[lane] = j
    for lane, r in reserved.items():
        if blockers.get(r["id"]) is None and (winner is None or _lane(winner) == lane):
            return (
                r,
                set(),
            )  # it fits: the reservation hands it the lane ahead of priority order
    if (
        winner is not None
        and _lane(winner) in reserved
        and int(winner.get("priority", 0)) < WINDOW_PRIORITY
    ):
        return None, set(reserved)
    return winner, set(reserved)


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
    """True for a p<0 backlog job on an M5 that has been idle for IDLE_ADMIT_S: it skips the grace and the active-lines holds (not the quiet window of a --quiet job)."""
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
    if not preempt:
        reap_superseded(jobs, clock.now())
    pending = [
        j
        for j in jobs
        if j["state"] == "pending"
        and not j.get("cancel")
        and (not preempt or j in _preempting([j], jobs))
    ]
    blocker = _preempt_blocker if preempt else _blocker
    now = clock.now()
    first = window_first(gate.cfg)
    _mark_window(jobs, gate, now, first)
    blockers = {j["id"]: blocker(j, gate, cpu=False) for j in pending}
    pending = [j for j in pending if j["state"] == "pending"]  # one may be refused
    drained: set = set()
    in_window = not preempt and window_waiting(jobs)
    if in_window:
        winner = _window_pick(jobs, blockers, first, now)
    else:
        starved = None if preempt else starved_job(jobs, pending, now)
        winner = _pick(
            jobs,
            lambda j: (
                j["id"] in blockers
                and blockers[j["id"]] is None
                and (preempt or j is starved or not _backlog_grace_hold(jobs, j, now))
            ),
            interleave=not preempt,
        )
    if not preempt and not in_window:
        production_off = not gate.enabled or gate.production_off(now)
        winner = _hold_for_memory(
            jobs,
            blockers,
            winner,
            now,
            capacity_gb=None if production_off else gate.memory_capacity_gb,
        )
        # not beside a serving production: what is too big there waits for a window, and an empty lane frees nothing for it
        # (12-24: a 79 GB job kept 100 small ones waiting while production was up)
        if production_off:
            winner, drained = _drain_reservation(jobs, blockers, winner, now)
    for job in pending:
        if job is not winner:
            _release_quiet_hold(job, now)
        why = blockers[job["id"]]
        if why is None and job is not winner:
            why = (
                "drain"
                if _lane(job) in drained and blockers.get(job["id"]) is None
                else "slot"
            )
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
                    paths.jobs / f"{job['id']}.json",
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
            _patch_job(paths.jobs / f"{job['id']}.json", waiting=why)
        job["waiting"] = why
    if not preempt and winner is not None and winner["waiting"] == "cpu":
        filler = _filler(jobs, pending, blockers, winner, now)
        if filler is not None:
            # The head's hold is released: after the filler it starts a fresh quiet window,
            # and no second filler starts before it has waited FILLER_WAIT_S again.
            _release_quiet_hold(winner, now)
            return filler
    if not preempt and winner is not None and winner["waiting"] is None:
        other = _defer_for_quiet(winner, pending, blockers, now)
        if other is not None:
            return other
    return winner if winner is not None and winner["waiting"] is None else None


# A timing job whose quiet wait timed out is not started under interference (11-20..11-26: 33 jobs, 371 GPU-min, every one discarded by the A/B
# driver as untrusted timing): it steps aside for the next runnable pending job and gets a fresh quiet window, at most this many times; after
# that it starts and is flagged contended as before. Status names the interfering process of the last deferral.
MAX_QUIET_DEFERRALS = int(os.environ.get("GPUQ_QUIET_DEFERRALS", 3))


def _defer_for_quiet(
    winner: dict, pending: list[dict], blockers: dict, now: float
) -> dict | None:
    if (
        not (requires_quiet(winner) and winner.get("quiet_timeout"))
        or winner.get("quiet_deferrals", 0) >= MAX_QUIET_DEFERRALS
    ):
        return None
    cands = [
        j
        for j in pending
        if j is not winner
        and blockers.get(j["id"]) is None
        and j.get("device", "m5") in {"m5", "any"}
        and not j.get("quiet_timeout")
        and (not winner.get("in_window") or j.get("in_window"))
    ]
    if not cands:
        return None  # nothing else to run: waiting would idle the GPU, start (flagged) as before
    cands.sort(key=lambda j: (-j.get("priority", 0), j.get("submitted", 0)))
    n = winner.get("quiet_deferrals", 0) + 1
    winner.update(
        quiet_deferrals=n,
        quiet_defer_reason=winner.get("quiet_last_blocker")
        or winner.get("quiet_hold_reason"),
        quiet_timeout=False,
        quiet_since=None,
        quiet_wait_started=now,
        quiet_hold_started=None,
        waiting="cpu",
    )
    _patch_job(
        paths.jobs / f"{winner['id']}.json",
        quiet_deferrals=n,
        quiet_defer_reason=winner["quiet_defer_reason"],
        quiet_timeout=False,
        quiet_since=None,
        quiet_wait_started=now,
        quiet_hold_started=None,
        waiting="cpu",
    )
    _dlog(
        "quiet deferral",
        job=winner["id"],
        n=n,
        behind=cands[0]["id"],
        why=winner["quiet_defer_reason"],
    )
    return cands[0]


# Aging. Ordinary aging never raises priority; bounded starvation admission below can invert it (2026-11-28 audit: a p4 that waited 60 min reached eff p6, tied a fresh p6
# and won by age; p3 verification jobs then sat 6 h behind p4/p6 work). A pending job at priority >= 0 keeps its
# declared priority; waiting AGE_S only wins it a tie by submit time against jobs of the SAME declared priority
# (an old p1 beats a fresh p1 stream of another owner). A lower-priority job that waited AGE_STARVE_S gets ONE
# admission per lane per AGE_STARVE_WINDOW_S (see starved_job, the same path as p<0 backlog): that bounded share is
# the only way waiting lets a job pass a higher declared priority.
# Env: GPUQ_AGE_S, GPUQ_AGE_STARVE_S, GPUQ_AGE_STARVE_WINDOW_S.
AGE_S = float(os.environ.get("GPUQ_AGE_S", 30 * 60))
# a long job this old no longer waits behind short ones
LONG_AS_SHORT_S = float(os.environ.get("GPUQ_LONG_AS_SHORT_S", 2 * 3600))
AGE_STARVE_S = float(os.environ.get("GPUQ_AGE_STARVE_S", 2 * 3600))
AGE_STARVE_WINDOW_S = float(os.environ.get("GPUQ_AGE_STARVE_WINDOW_S", 3600))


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


# Starvation admission. The backlog grace hold
# keeps it out while any p>=0 job was submitted in the last BACKLOG_ACTIVE_S, so a never-idle queue parked a p-1
# job for 23 h (2026-11-25). A p<0 job that has waited STARVE_S gets ONE admission per lane per STARVE_WINDOW_S
# (counted from the last starved job's start or end, read from the job files, so a daemon restart keeps it) at
# priority STARVE_PRIORITY, exempt from the grace and line-hold filters. It never preempts (preemption reads the
# raw priority) and the oldest starved job goes first. Env: GPUQ_STARVE_S, GPUQ_STARVE_PRIORITY, GPUQ_STARVE_WINDOW_S.
STARVE_S = float(os.environ.get("GPUQ_STARVE_S", 4 * 3600))
STARVE_PRIORITY = int(os.environ.get("GPUQ_STARVE_PRIORITY", 2))
STARVE_WINDOW_S = float(os.environ.get("GPUQ_STARVE_WINDOW_S", 6 * 3600))


# A starved job is cancelled as superseded instead of admitted when its tree is no longer the one worth measuring:
# its line later submitted the same gate on another tree (a newer head), or it is a speed / public measurement of a
# commit more than STALE_COMMITS main commits behind (2026-11-25: the first starvation admission was an 11-24 public
# measurement of a 114-commit-old tree; it ran 48 min at 84.7 GB and held ten merge gates behind wait-mem).
STALE_COMMITS = int(os.environ.get("GPUQ_STALE_COMMITS", 60))
_MEASURE = re.compile(r"(^|-)(speed|pub|perf\d*)(-|$)")
_SHA_TOK = re.compile(r"^(?:[0-9a-f]{7,12}|t\d{5,})$")
_BEHIND: dict = {}


def _label_key(label: str) -> str:
    return "-".join(t for t in (label or "").split("-") if not _SHA_TOK.match(t))


def _tree_sha(job: dict) -> str:
    p = Path(job.get("cwd") or "")
    return p.name if p.parent.name == "snapshots" else ""


def _line(job: dict) -> str:
    env = job.get("env")
    return (env.get("YV_LINE") or "") if isinstance(env, dict) else ""


def commits_behind(sha: str, now: float) -> int | None:
    """Main commits not in `sha` (cached 10 min); None when git cannot say."""
    hit = _BEHIND.get(sha)
    if hit and now - hit[0] < 600:
        return hit[1]
    n = None
    try:
        r = subprocess.run(
            [
                "git",
                "-C",
                str(Path(__file__).resolve().parents[2]),
                "rev-list",
                "--count",
                f"{sha}..main",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if r.returncode == 0:
            n = int(r.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    _BEHIND[sha] = (now, n)
    return n


def _newer_tree_index(jobs: list[dict]) -> dict:
    """(line, label key) -> up to two newest live submissions on distinct trees: [(submitted, id, tree), ...]."""
    idx: dict = {}
    for j in jobs:
        line = _line(j)
        if not line or j.get("state") == "cancelled" or j.get("cancel"):
            continue
        ent = idx.setdefault((line, _label_key(j.get("label", ""))), [])
        item = (float(j.get("submitted") or 0), j["id"], _tree_sha(j))
        ent.append(item)
        ent.sort(key=lambda e: -e[0])
        # keep the newest, then the newest on a different tree than it
        keep = ent[:1] + [e for e in ent[1:] if e[2] != ent[0][2]][:1]
        ent[:] = keep
    return idx


def superseded_reason(
    job: dict, jobs: list[dict], now: float, index: dict | None = None
) -> str | None:
    line, sha = _line(job), _tree_sha(job)
    if line:
        if index is None:
            index = _newer_tree_index(jobs)
        t = float(job.get("submitted") or 0)
        for sub, jid, tree in index.get((line, _label_key(job.get("label", ""))), ()):
            if jid != job.get("id") and sub > t and tree != sha:
                return f"line {line} submitted {jid} on a newer tree"
    if sha and _MEASURE.search(job.get("label", "")):
        n = commits_behind(sha, now)
        if n is not None and n > STALE_COMMITS:
            return f"measures {sha}, {n} main commits behind (> {STALE_COMMITS})"
    return None


def reap_superseded(jobs: list[dict], now: float) -> None:
    """Cancel starving backlog jobs whose tree is superseded (they never earn the starvation admission)."""
    index = None
    for j in jobs:
        if (
            j.get("state") == "pending"
            and not j.get("cancel")
            and j.get("priority", 0) < 0
            and now - j.get("submitted", now) >= STARVE_S
        ):
            if index is None:
                index = _newer_tree_index(jobs)
            why = superseded_reason(j, jobs, now, index)
            if why:
                j.update(cancel=True, cancel_reason="superseded: " + why)
                _patch_job(
                    paths.jobs / f"{j['id']}.json",
                    cancel=True,
                    cancel_reason=j["cancel_reason"],
                )
                _dlog("starved job superseded", job=j["id"], why=why)


def starved_job(jobs: list[dict], pending: list[dict], now: float) -> dict | None:
    """The one pending job that earns a starvation admission now, or None. A backlog job (p < 0) after STARVE_S
    (one per lane per STARVE_WINDOW_S); a p >= 0 job after AGE_STARVE_S that bounded aging leaves below the
    waiting top (one per lane per AGE_STARVE_WINDOW_S, its own counter). Backlog goes first."""
    wt = _waiting_top(pending)
    for aged in (False, True):
        cands = [
            j
            for j in pending
            if j.get("state") == "pending"
            and not j.get("cancel")
            and (
                (
                    j.get("priority", 0) >= 0
                    and _eff_priority(j, now, wt) < wt
                    and now - j.get("submitted", now) >= AGE_STARVE_S
                )
                if aged
                else (
                    j.get("priority", 0) < 0
                    and now - j.get("submitted", now) >= STARVE_S
                )
            )
        ]
        if not cands:
            continue
        job = min(cands, key=lambda j: j["submitted"])
        lane = _lane(job)
        if lane == "m5" and window_waiting(jobs):
            continue
        mark, window = (
            ("aged_admit", AGE_STARVE_WINDOW_S)
            if aged
            else ("starved_admit", STARVE_WINDOW_S)
        )
        for j in jobs:
            if j.get(mark) and _lane(j) == lane:
                last = max(float(j.get("started") or 0), float(j.get("ended") or 0))
                if j.get("state") == "running" or now - last < window:
                    break
        else:
            return job
    return None


def _eff_priority(
    job: dict, now: float | None = None, ceiling: int | None = None
) -> int:
    """Effective priority: the declared one, clamped by a lead cap. Waiting never lifts it (see the Aging note);
    a backlog job (p < 0) reaches the queue only through the bounded starvation admission (starved_job)."""
    p = job.get("priority", 0)
    return min(p, job.get("priority_cap", p))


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
    """Highest priority first, except the bounded starvation admission (starved_job).
    Within it, the owner that last ran longest ago
    (round-robin across agents), then that owner's oldest job. `eligible` filters
    out jobs the serving gate / memory admission currently blocks."""
    pending = [j for j in jobs if j["state"] == "pending"]
    if eligible is not None:
        pending = [j for j in pending if eligible(j)]
    if not pending:
        return None
    now = clock.now()
    pending = _hold_filter(jobs, pending, now)
    if not pending:
        return None
    wt = _waiting_top(pending)
    starved = starved_job(jobs, pending, now)

    def eff(j):
        if j is starved:
            if j.get("priority", 0) >= 0:
                return (
                    wt  # aged starvation admission: runs now, one per lane per window
                )
            return max(_eff_priority(j, now, wt), STARVE_PRIORITY)
        return _eff_priority(j, now, wt)

    top = max(eff(j) for j in pending)
    pending = [j for j in pending if eff(j) == top]
    # Turns are per device: an owner's M3 correctness jobs must not push its M5 jobs
    # back (2026-10-06: main's M3 sweeps starved main's yv long run for an hour).
    last: dict[tuple[str, str], float] = {}
    for j in jobs:
        if "started" in j:
            k = (_owner(j), _lane(j))
            last[k] = max(last.get(k, 0.0), j["started"])
    # Within a priority: verdict jobs (--gate), then short ones (a check's label, or a
    # declared timeout the short lane takes; a long one counts as short once it has
    # waited LONG_AS_SHORT_S), then the line served longest ago, then age. No line waits
    # for another's whole backlog, and no job waits for ever behind short ones.
    winner = min(
        pending,
        key=lambda j: (
            not j.get(
                "gate"
            ),  # --gate: a verdict job never waits behind a same-priority backlog
            j is not starved,
            -max(
                j.get("priority", 0), 0
            ),  # raw priority breaks ties after gate/starvation precedence
            # short jobs first, and a long one that has waited LONG_AS_SHORT_S counts as short
            not (
                _is_short(j)
                or not _long(j)
                or now - j.get("submitted", now) >= LONG_AS_SHORT_S
            ),
            # then the line served longest ago: every line gets its turn, however many jobs another has queued
            last.get((_owner(j), _lane(j)), 0.0),
            j["submitted"],
        ),
    )
    if winner is starved:
        winner["aged_admit" if winner.get("priority", 0) >= 0 else "starved_admit"] = (
            True
        )
    if interleave:
        every = [j for j in jobs if j["state"] == "pending" and not j.get("cancel")]
        if eligible is not None:
            every = [j for j in every if eligible(j)]
        return _interleave_choice(jobs, every, winner, now) or winner
    return winner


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
    starved = starved_job(jobs, pending, now)
    if starved is not None:
        return pending
    owner, tenure, idle, last_prio = held
    if tenure >= HOLD_MAX_S:
        return pending
    # 12-21 17:19-17:3x: a verification parent's capture children run from a snapshot tree, so _owner made them another
    # line; the paused p9 parent held the lane for its own line and its p1 children were held out of it: nothing ran.
    # A child belongs to its parent's line.
    by_id = {j["id"]: j for j in jobs}

    def _line(j: dict) -> str:
        parent = by_id.get((j.get("env") or {}).get(PARENT_ENV))
        return _owner(parent) if parent is not None else _owner(j)

    longs = [
        j
        for j in pending
        if j.get("device", "m5") == "m5" and _long(j) and not j.get("gate")
    ]
    # Tenure counts run time only, so a holder with a deep queue kept other lines out for hours of wall time
    # (2026-11-17: a GLM job waited 2.6 h behind one line's sweep). Another line's job that has waited
    # HOLD_WAIT_MAX_S ends the hold; aging then orders the lane.
    if any(
        _line(j) != owner and now - j.get("submitted", now) >= HOLD_WAIT_MAX_S
        for j in longs
    ):
        return pending
    wt = _waiting_top(pending)
    mine = [_eff_priority(j, now, wt) for j in longs if _line(j) == owner]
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
            j in longs and _line(j) != owner and _eff_priority(j, now, wt) <= ceiling
        )
    ]


def _m3_eligible(j: dict) -> bool:
    """Can the laptop lane take this job? Checkpoints it may not copy are refused at submit
    (m3_refused), so an `any` job with one stays on the M5 lane."""
    return bool(
        not j.get("cancel")
        and not j.get("quiet")
        and not j.get("m3_refused")
        and float(
            j["mem_requested_gb"]
            if j.get("mem_requested_gb") is not None
            else j.get("mem_gb", DEFAULT_MEM_GB)
        )
        <= 28
    )


def _claim(job: dict, lane: str) -> bool:
    """Atomic reservation shared by the dispatcher and local priority preemption."""
    with CLAIM_LOCK:
        path = paths.jobs / f"{job['id']}.json"
        with job_lock(path):
            current = _read(path)
            if (
                current.get("state") != "pending"
                or current.get("cancel")
                or start_block()
            ):
                return False
            # ``starting`` until the pid is on record: a daemon that finds the record in that state knows the job never got further
            job.update(
                device=lane,
                state="running",
                started=clock.now(),
                remote_host=None,
                starting=True,
            )
            if lane == "m3":
                from gpuq_remote import config

                job["remote_host"] = config(job["env"])[0]
            _write(path, job)
        return True


def _preempt_blocker(job: dict, gate: ServingGate, cpu=True) -> str | None:
    """Admission while the stopped low-priority job remains resident.

    Available memory already excludes resident allocations. Unlike ordinary
    serial admission, preemption always checks memory and fails closed if unknown.
    """
    if ledger_of(gate) is not None:
        return _blocker(job, gate, cpu=cpu)
    need = _need_gb(job)
    if need > 0:
        available = free_memory_gb()
        if available is None or available - need < gate.reserve_gb:
            return "mem"
    if (
        gate.enabled
        and not serving_ok(job)
        and not gate.may_start(strict=timing_job(job))
    ):
        return "idle"
    return _cpu_blocker(job, gate) if cpu else None


PARENT_ENV = "GPUQ_PARENT_JOB"
PARENT_TOOLS = {"yunshu-verify", "yunshu_verify", "yv"}
# A verification parent (yunshu-verify / yv quality) is a waiter: it holds a few GB while its capture children (the real GPU work)
# run. Its declared memory is the CHILDREN'S (12-21 01:04: a 45 GB parent whose real footprint was 6.4 GB held the single m5 lane
# while its 17 children and the lead window's p9 jobs waited behind it: a deadlock until the lead cancelled the parent).
PARENT_MEM_GB = float(os.environ.get("GPUQ_PARENT_MEM_GB", 4))


def is_verify_parent(cmd: list[str]) -> bool:
    """True for a ``yunshu-verify quality`` / ``yv quality`` command (also ``-m yunshu_verify quality``)."""
    # 12-21: rsi-1 submitted `sh -c "cd wt && .venv/bin/python -m yunshu_verify quality ..."` (one shell string): the per-element
    # check missed it, the parent got the 10-minute stall and died at 13:06 while its 17 children waited (all cancelled).
    words: list[str] = []
    for c in cmd:
        try:
            words += shlex.split(c) if " " in c else [c]
        except ValueError:
            words += c.split()
    names = [os.path.basename(w) for w in words]
    return "quality" in names and any(n in PARENT_TOOLS for n in names)


def waiting_parent(job: dict, jobs: list[dict]) -> bool:
    """A running verification parent with at least one child (``GPUQ_PARENT_JOB`` = its id) pending or running: it only waits, so
    anything pending may pause it and run on the lane (its children included), at any priority."""
    if job.get("state") != "running" or not is_verify_parent(job.get("cmd") or []):
        return False
    return any(
        j["state"] in ("pending", "running")
        and not j.get("cancel")
        and (j.get("env") or {}).get(PARENT_ENV) == job["id"]
        for j in jobs
    )


def _preempting(jobs: list[dict], all_jobs: list[dict] | None = None) -> list[dict]:
    """Pending jobs allowed to pause a running backlog job. Raw priority, not aged:
    an aged backlog job must never preempt another backlog job (each nested job
    would pause the previous one and start the next, stacking resident jobs).

    A running verification parent that only waits for children (``waiting_parent``) yields the lane to everything pending: its own
    children, whatever their priority, join the p>=0 jobs as preemptors (``all_jobs``: the queue they are judged against)."""
    parents = {j["id"] for j in (all_jobs or ()) if waiting_parent(j, all_jobs or [])}
    return [
        j
        for j in jobs
        if j["state"] == "pending"
        and not j.get("cancel")
        and (
            j.get("priority", 0) >= 0 or (j.get("env") or {}).get(PARENT_ENV) in parents
        )
    ]


KEY_PEAK_WINDOW_S = 30 * 24 * 3600
LEARN_RUNS = 8  # the newest runs of a workload that say what it needs
LEARN_SPREAD = 1.5  # largest over smallest peak from which a workload counts as having more than one size
UNDECLARED_GB = 4.0  # a job declared at 0 GB is planned at its learned peak from here on; below it is not worth a memory check
_LEARNED: dict = {"t": -1e18, "peaks": {}, "floors": {}, "cold": True}
LEARNED_FILE_S = 120.0  # a cold process trusts learned.json this young
_NUM_TOK = re.compile(r"^r?\d+$")
_SUFFIX_TOK = re.compile(r"^([a-z]{2,})\d+$")


def _workload(job: dict) -> str:
    """Stable key of the workload a job repeats: the label without shas / run counters, plus the submitter's
    ``workload`` (the model for verify A/B jobs). The first label token is NOT enough: every verify job is ``ab-...``,
    so one 27B A/B at 85 GB made 0.8B A/B jobs reserve 85 GB."""
    toks = [
        t
        for t in (job.get("label") or "").split("-")
        if not (_SHA_TOK.match(t) or _NUM_TOK.match(t))
    ]
    if toks and (m := _SUFFIX_TOK.match(toks[-1])):
        toks[-1] = m[1]  # a trailing run counter (bigmoe-bisect-ds2 -> ds)
    stem = "-".join(toks)
    wl = job.get("workload")
    return f"{stem}|{wl}" if wl else stem


def _planned_peak(runs: list[tuple[float, float]]) -> float:
    """The peak to plan for from [(ended, GB)]: the largest of the newest LEARN_RUNS runs, or of all of them when they are far apart
    (eight small runs must not hide the big one: curve-160 at 92 GB after curve-40 at 18)."""
    every = [gb for _, gb in runs]
    if max(every) > LEARN_SPREAD * min(every):
        return max(every)
    return max(gb for _, gb in sorted(runs)[-LEARN_RUNS:])


def _learn(now: float) -> dict:
    """Planned peak (``_planned_peak``) and last overrun floor per workload over KEY_PEAK_WINDOW_S, one pass over the live + archived
    jobs, cached 30 s (``_need_gb`` runs per pending job per poll)."""
    if _LEARNED.pop(
        "cold", False
    ):  # a cold process (submit): reuse the daemon's recent result instead of parsing the archive
        saved = _read(paths.root / "learned.json")
        try:
            saved_t = float(saved.get("t")) if isinstance(saved, dict) else None
        except (TypeError, ValueError):
            saved_t = None
        if (
            saved_t is not None
            and saved_t <= now + 5
            and now - saved_t <= LEARNED_FILE_S
            and isinstance(saved.get("peaks"), dict)
            and isinstance(saved.get("floors"), dict)
            # a job that ended after the file was written, or a live one carrying a peak / overrun stamp, is
            # something to learn from that the file lacks: recompute
            and not any(
                (j.get("ended") or 0) > saved_t
                or (
                    j.get("state") not in FINAL
                    and (j.get("overrun_gb") or j.get("peak_gb"))
                )
                for j in _jobs()
            )
        ):
            _LEARNED.update(t=now, peaks=saved["peaks"], floors=saved["floors"])
    if now - _LEARNED["t"] > 30:
        machine = _machine_gb()
        seen: dict[
            str, list[tuple[float, float]]
        ] = {}  # by workload, and by workload + arguments
        last: dict[str, tuple[float, float]] = {}
        for j in _jobs() + _archived():
            t = j.get("ended", j.get("started", 0.0))
            if now - t >= KEY_PEAK_WINDOW_S:
                continue
            k = _workload(j)
            gb = float(j.get("peak_gb") or 0.0)
            # a "peak" above the machine's physical memory is a measurement artefact, not a need (12-17: 146.5 and 139.6 GB on a 137 GB
            # machine); it must not hide the real peaks of the other runs either
            if k and 0 < gb <= machine:
                seen.setdefault(k, []).append((t, gb))
                seen.setdefault(f"{k}#{arg_key(j)}", []).append((t, gb))
            ov = float(j.get("overrun_gb") or 0.0)
            if k and 0 < ov <= machine and t > last.get(k, (-1e18, 0.0))[0]:
                last[k] = (t, ov)
        peaks = {k: _planned_peak(v) for k, v in seen.items()}
        floors = {
            k: round(v[1] * gpuq_overrun.OVERRUN_MARGIN, 1) for k, v in last.items()
        }
        _LEARNED.update(t=now, peaks=peaks, floors=floors)
        with contextlib.suppress(OSError):
            _write(
                paths.root / "learned.json",
                {"t": now, "peaks": peaks, "floors": floors},
            )
    return _LEARNED


def _reserve_gb() -> float:
    from gpuq_serving import DEFAULT_RESERVE_GB, load_serving_config

    try:
        return float(load_serving_config().get("reserve_gb", DEFAULT_RESERVE_GB))
    except Exception:  # noqa: BLE001
        return DEFAULT_RESERVE_GB


def _machine_gb() -> float:
    """Physical memory, from the budget derived from it."""
    reserve = _reserve_gb()
    return gpuq_overrun.budget_gb(reserve) / gpuq_overrun.ADMIT_SHARE + reserve


def _need_gb(job: dict) -> float:
    """Memory a job needs: its declaration, raised to the largest peak footprint the same workload actually reached
    (declarations go stale: a 27B probe declared 24 GB and used 49) or to its last overrun peak + 5%. The raise is
    capped at the machine budget (total - production reserve): a number no admission can satisfy would block the job
    forever; a declaration above the budget is kept as declared."""
    asked = job.get("mem_requested_gb")
    need = float(job.get("mem_gb", DEFAULT_MEM_GB) if asked is None else asked)
    learned = _learn(clock.now())
    k = _workload(job)
    peaks = learned["peaks"]
    # its own arguments have run before: that is what it needs; else the workload's figure
    peak = peaks.get(f"{k}#{arg_key(job)}") or peaks.get(k, 0.0)
    raised = max(peak, learned["floors"].get(k, 0.0))
    # an impossible number may still come from a learned.json written by an older version
    if raised <= need or raised > _machine_gb() or need <= 0 and raised < UNDECLARED_GB:
        return need
    return max(need, min(raised, gpuq_overrun.budget_gb(_reserve_gb())))
