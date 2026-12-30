"""The queue's directories and the two file helpers every gpuq module shares.

``paths`` is one object read at call time (``paths.jobs``, never a copy taken at import), so a test or a second queue
directory only has to call ``paths.configure(root)``; modules that were split out of gpuq.py see the change at once.
"""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
import time
from pathlib import Path


class Paths:
    """State directory layout: jobs/, logs/ and tmp/ under one root ($GPUQ_DIR, default ~/.cache/yunshu/gpuq)."""

    root: Path
    jobs: Path
    logs: Path
    archive: Path  # finished jobs older than GPUQ_ARCHIVE_DAYS (jobs/archive/<id>.json, same records)
    tmps: Path  # per-job temp dirs (Core ML compiles, pytest, HF, MLX scratch), removed when the job ends

    def __init__(self) -> None:
        self.configure()

    def configure(self, root: str | Path | None = None) -> None:
        self.root = Path(
            root or os.environ.get("GPUQ_DIR", "~/.cache/yunshu/gpuq")
        ).expanduser()
        self.jobs = self.root / "jobs"
        self.logs = self.root / "logs"
        self.archive = self.jobs / "archive"
        self.tmps = self.root / "tmp"


paths = Paths()

POLL_S = 2.0  # fallback tick; job end and submit wake the scheduler at once (see WAKE_FILE / _wake_wait)


class Clock:
    """Wall clock every gpuq module reads (``clock.now()``); a test replaces ``now`` on this one object."""

    def now(self) -> float:
        return time.time()


clock = Clock()


def job_path(jid: str) -> Path:
    """The record of a job by id: the live file, else the archived one (live path when neither exists)."""
    live = paths.jobs / f"{jid}.json"
    old = paths.archive / f"{jid}.json"
    return old if not live.exists() and old.exists() else live


def job_files(directory: Path, since: float | None = None) -> list[Path]:
    """Every job record file of a jobs directory: live ones and the archive/ subdirectory's, sorted by name.
    With ``since`` (epoch seconds) an archived record last written before it is left out without being opened: a
    finished job's file is written when it ends, so a reader of a recent window never parses the old archive."""
    archived = (directory / "archive").glob("*.json")
    if since is not None:
        archived = (p for p in archived if _mtime(p) >= since)
    return sorted([*directory.glob("*.json"), *archived], key=lambda p: p.name)


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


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


def machine_lock_path() -> Path:
    """One lock for all queue directories of a user on this machine: two daemons would share one GPU without knowing it
    (a "dry run" in a throwaway $GPUQ_DIR ran four captures beside a speed measurement, 2026-12-30). Not under $HOME, which
    probes replace. A test points $GPUQ_MACHINE_LOCK at its own directory."""
    return Path(
        os.environ.get("GPUQ_MACHINE_LOCK") or f"/tmp/yunshu-gpuq-{os.getuid()}.lock"
    )


def other_queue() -> str:
    """The queue directory whose daemon has the GPU of this machine, "" when none or when it is this one."""
    try:
        with open(machine_lock_path(), "r+") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
                return ""
            except BlockingIOError:
                owner = f.read().strip()
    except FileNotFoundError:
        return ""
    return "" if owner == str(Path(paths.root).resolve()) else owner or "another queue"


def _daemon_running() -> bool:
    paths.root.mkdir(parents=True, exist_ok=True)
    try:
        with open(paths.root / "daemon.lock", "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(f, fcntl.LOCK_UN)
        return False
    except BlockingIOError:
        return True


def hold_state(now: float | None = None) -> dict | None:
    """The operator's hold (`gpuq hold --until HH:MM`), or None when there is none or its time has passed. It needs no process to
    stay alive and survives a daemon restart; an unreadable file holds nothing."""
    data = _read(paths.root / "hold.json")
    try:
        until = float(data["until"])
    except (KeyError, TypeError, ValueError):
        return None
    return data if (clock.now() if now is None else now) < until else None


def _dlog(event: str, **kw) -> None:
    """One timestamped daemon.log line (epoch seconds with ms), so idle gaps can be attributed."""
    extra = " ".join(f"{k}={v}" for k, v in kw.items())
    print(
        f"{time.strftime('%H:%M:%S')} t={clock.now():.3f} {event} {extra}".rstrip(),
        flush=True,
    )
