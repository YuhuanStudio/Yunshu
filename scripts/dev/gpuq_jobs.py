"""The GPU queue's job records: loading and capping them, patching a job file, and the lane / owner / length predicates."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

from gpuq_contention import job_lock
from gpuq_digest import output_paths
from gpuq_state import _read, _write, clock, paths

DEFAULT_MEM_GB = 24.0
# --serving-ok means "may run beside production": only a job that fits beside it. 12-18 22:34 an 85 GB serving-ok capture
# started while a deploy had production unloaded; production reloaded under a 695K-token prompt, swap reached 165 GB and
# the host was reset by the watchdog at 22:46. A bigger job runs in a lead window (production paused), never beside it.
# 60 GB: the quality tool's teacher-forced captures (54 GB, user 12-11: they run beside production) stay allowed.
SERVING_OK_MAX_GB = float(os.environ.get("GPUQ_SERVING_OK_MAX_GB", 60))


def serving_ok(job: dict) -> bool:
    """The job may bypass the production-idle gate: it asked to, and its declared memory fits beside production."""
    need = max(float(job.get("mem_gb") or 0), float(job.get("mem_requested_gb") or 0))
    return bool(job.get("serving_ok")) and need <= SERVING_OK_MAX_GB


# Short-job lane: a job declaring --timeout <= SHORT_MIN minutes may run between the cells of a
# long suite (see _interleave_choice). Env: GPUQ_SHORT_MIN, GPUQ_SHORT_WAIT_S, GPUQ_SHORT_SHARE.
SHORT_MIN = float(os.environ.get("GPUQ_SHORT_MIN", 10))


def _priority_caps() -> dict[str, int]:
    """Lead policy: $GPUQ_DIR/priority_caps.json maps a label prefix to the highest priority its jobs
    may take ({"bigmoe-": -2}); re-read every loop, so secondary work lines can be demoted without
    restarting workers or resubmitting their jobs."""
    caps = _read(paths.root / "priority_caps.json")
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


# Parsed job files keyed by (mtime_ns, size). Every job write is a rename into paths.jobs,
# so an unchanged directory mtime means no file changed: the daemon polls every 2 s
# and re-reading ~2000 files each time cost it half a core (counted as foreign CPU
# by quiet timing jobs). A full rescan still happens every JOBS_RESCAN_S.
_JOBS_CACHE: dict = {"dir": None, "key": None, "t": 0.0, "t_full": 0.0, "files": {}}

JOBS_RESCAN_S = 30.0


# What a finished record carries that no list reader looks at: the CPU samples alone were 56 KB of each record, and the
# daemon held 3.2 GB for 2,800 live and 8,000 archived records (B-539). The file on disk keeps everything.
_HEAVY = (
    "cpu_samples",
    "cpu_name_sum_pct",
    "cpu_name_max_pct",
    "cpu_admission_sample",
    "memory_processes",
)
_KEPT_ENV = (
    "GPUQ_OWNER",
    "YV_LINE",
    "GPUQ_PARENT_JOB",
)  # who a finished job belonged to


def _slim(data: dict) -> dict:
    """A finished record as the lists need it (an unfinished one is returned whole: it is written back)."""
    if data.get("state") not in FINAL:
        return data
    env = data.get("env")
    out = {k: v for k, v in data.items() if k not in _HEAVY}
    if isinstance(env, dict):
        out["env"] = {k: env[k] for k in _KEPT_ENV if k in env}
    return out


def _job_protos() -> tuple[int, list]:
    """(version, [(prototype dict, raw JSON or None)]) of the parsed job files; the version
    changes only when a file was added, changed or removed."""
    try:
        key = paths.jobs.stat().st_mtime_ns
    except OSError:
        return -1, []
    c = _JOBS_CACHE
    now = time.monotonic()
    if c["dir"] != str(paths.jobs) or c["key"] != key or now - c["t"] > JOBS_RESCAN_S:
        files = {} if c["dir"] != str(paths.jobs) else c["files"]
        fresh = {}
        # A job write bumps the directory mtime. Between the periodic full rescans only names that are new or
        # unfinished are stat'ed: a finished record is immutable (a rare in-place edit is seen by the next rescan).
        full = c["dir"] != str(paths.jobs) or now - c["t_full"] > JOBS_RESCAN_S
        with os.scandir(paths.jobs) as it:
            for e in it:
                if not e.name.endswith(".json") or not e.is_file():
                    continue
                old = files.get(e.name)
                if not full and old is not None and old[2] is None:
                    fresh[e.name] = old
                    continue
                try:
                    st = e.stat()
                except OSError:
                    continue
                sig = (st.st_mtime_ns, st.st_size)
                old = files.get(e.name)
                if old is not None and old[0] == sig:
                    fresh[e.name] = old
                elif data := _read(paths.jobs / e.name):
                    # one incomplete record must not make every submit and poll fail
                    data.setdefault("id", e.name[:-5])
                    data.setdefault("submitted", st.st_mtime)
                    data.setdefault("state", "lost")
                    data = _slim(data)
                    raw = None if data.get("state") in FINAL else json.dumps(data)
                    fresh[e.name] = (sig, data, raw)
        if c["dir"] != str(paths.jobs) or {k: v[0] for k, v in fresh.items()} != {
            k: v[0] for k, v in files.items()
        }:
            c["version"] = c.get("version", 0) + 1
        c.update(
            dir=str(paths.jobs),
            key=key,
            t=now,
            t_full=now if full else c["t_full"],
            files=fresh,
        )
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
    key = (str(paths.jobs), version, tuple(sorted(caps.items())))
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


ARCHIVE_DAYS = float(
    os.environ.get("GPUQ_ARCHIVE_DAYS", 7)
)  # finished jobs older than this move to jobs/archive/
HISTORY_DAYS = float(
    os.environ.get("GPUQ_HISTORY_DAYS", 30)
)  # the archive is read back this far by history readers
_ARCHIVE_EVERY_S = 3600.0
_ARCHIVED: dict = {"dir": None, "key": None, "t": 0.0, "files": {}, "rows": []}


def archive_old(now: float | None = None, days: float | None = None) -> int:
    """Move finished jobs that ended more than ``days`` (GPUQ_ARCHIVE_DAYS, default 7) ago, with their lock files,
    from jobs/ into jobs/archive/. The record is unchanged; the live scan, every poll and every list the daemon builds
    shrink to the recent jobs. ``_archived`` (history readers), ``job_path`` and ``job_files`` still reach archived records. Returns the count."""
    now = clock.now() if now is None else now
    cutoff = now - (ARCHIVE_DAYS if days is None else days) * 86400
    _job_protos()
    moved = 0
    for name, (_sig, data, _raw) in list(_JOBS_CACHE["files"].items()):
        if data.get("state") not in FINAL:
            continue
        ended = data.get("ended") or data.get("started") or data.get("submitted") or now
        if ended >= cutoff:
            continue
        paths.archive.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(paths.jobs / name, paths.archive / name)
        except OSError:
            continue
        (paths.jobs / (name + ".lock")).unlink(missing_ok=True)
        shutil.rmtree(paths.tmps / name[:-5], ignore_errors=True)
        moved += 1
    if moved:
        _JOBS_CACHE["t"] = _JOBS_CACHE["t_full"] = (
            0.0  # rescan: the directory changed under the cache
        )
    return moved


def _archived(now: float | None = None) -> list[dict]:
    """Archived jobs that ended within HISTORY_DAYS (read-only dicts, parsed once; the archive is immutable)."""
    now = clock.now() if now is None else now
    try:
        key = paths.archive.stat().st_mtime_ns
    except OSError:
        return []
    c = _ARCHIVED
    if (
        c["dir"] != str(paths.archive)
        or c["key"] != key
        or time.monotonic() - c["t"] > _ARCHIVE_EVERY_S
    ):
        old = {} if c["dir"] != str(paths.archive) else c["files"]
        floor = now - HISTORY_DAYS * 86400
        fresh = {}
        with os.scandir(paths.archive) as it:
            for e in it:
                if not e.name.endswith(".json"):
                    continue
                if e.name in old:
                    fresh[e.name] = old[e.name]
                    continue
                try:
                    if (
                        e.stat().st_mtime < floor
                    ):  # a record is last written when the job ends
                        continue
                except OSError:
                    continue
                if data := _read(paths.archive / e.name):
                    fresh[e.name] = _slim(data)
        rows = [
            d
            for d in fresh.values()
            if (d.get("ended") or d.get("started") or now) >= floor
        ]
        c.update(
            dir=str(paths.archive), key=key, t=time.monotonic(), files=fresh, rows=rows
        )
    return c["rows"]


_ARCHIVED_RECENT: dict = {"dir": None, "key": None, "days": None, "t": 0.0, "rows": []}


def _archived_recent(days: float, now: float | None = None) -> list[dict]:
    """Archived jobs written within ``days`` (a record is last written when its job ends). Only files that recent are
    parsed, so a short-window reader (submit: the 7-day timeout history) does not parse the 30-day archive cold."""
    now = clock.now() if now is None else now
    try:
        key = paths.archive.stat().st_mtime_ns
    except OSError:
        return []
    c = _ARCHIVED_RECENT
    if (c["dir"], c["key"], c["days"]) != (
        str(paths.archive),
        key,
        days,
    ) or time.monotonic() - c["t"] > _ARCHIVE_EVERY_S:
        floor = now - days * 86400
        rows = []
        with os.scandir(paths.archive) as it:
            for e in it:
                if not e.name.endswith(".json"):
                    continue
                try:
                    if e.stat().st_mtime < floor:
                        continue
                except OSError:
                    continue
                if data := _read(paths.archive / e.name):
                    rows.append(_slim(data))
        c.update(
            dir=str(paths.archive), key=key, days=days, t=time.monotonic(), rows=rows
        )
    return c["rows"]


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


def _long(job: dict) -> bool:
    return not (_lane_short(job) or _is_short(job) or job.get("interleaved"))


_SHORT = re.compile(r"(^|[-_])(tiny|smoke|dry)([-_]|$)", re.I)


def _is_short(job: dict) -> bool:
    return bool(_SHORT.search(job.get("label") or ""))


def _patch_job(path: Path, **kw) -> None:
    with job_lock(path):
        data = _read(path)
        if data:
            data.update(kw)
            _write(path, data)


_ARG_KEYS: dict = {}


def arg_key(job: dict) -> str:
    """The command of a job without its label and its output paths, as a short hash: two jobs with the same one do the same work."""
    cmd = tuple(str(w) for w in job.get("cmd") or [])
    label, cwd = job.get("label") or "\0", job.get("cwd") or "."
    known = (cmd, label, cwd, tuple(map(str, job.get("outputs") or [])))
    if known not in _ARG_KEYS:
        outs = {str(p) for p in output_paths(job)}
        words = [
            "OUT"
            if str(Path(cwd) / w.split("=", 1)[-1]) in outs
            else w.replace(label, "LABEL")
            for w in cmd
        ]
        if len(_ARG_KEYS) > 20_000:
            _ARG_KEYS.clear()
        _ARG_KEYS[known] = hashlib.sha1("\0".join(words).encode()).hexdigest()[:12]
    return _ARG_KEYS[known]


# What only the command line writes into a record the daemon already holds in memory.
CLI_KEYS = ("cancel", "cancel_reason")


def _save_job(path: Path, job: dict) -> None:
    """Write the daemon's record of a job it runs. A cancel the command line wrote since the daemon read the record is kept, in the file
    and in ``job``: writing the memory copy over it let the job run to its end (R3-TESTS Q7)."""
    with job_lock(path):
        disk = _read(path)
        job.update({k: disk[k] for k in CLI_KEYS if k in disk and k not in job})
        _write(path, job)


# A lead speed window raises its jobs to this priority after pausing production for them.
WINDOW_PRIORITY = int(os.environ.get("GPUQ_WINDOW_PRIORITY", 9))


def _reprioritize(path: Path, priority: int) -> bool:
    """Set a still-pending job's priority; False when it has started, finished or was cancelled."""
    with job_lock(path):
        data = _read(path)
        if not data or data.get("state") != "pending" or data.get("cancel"):
            return False
        # what the owner gave the job: a window raises jobs to WINDOW_PRIORITY and must still tell new work from the backlog
        before = int(data.get("priority", 0))
        if priority < WINDOW_PRIORITY:
            data["own_priority"] = priority
        else:
            data.setdefault("own_priority", before if before < WINDOW_PRIORITY else 0)
        data["priority"] = priority
        data["priority_requested"] = priority
        data["raised"] = clock.now()
        _write(path, data)
        return True


FINAL = {"done", "failed", "timeout", "stalled", "cancelled", "lost"}
