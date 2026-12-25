"""gpuq as a client of the server's job leases (``"ledger": true`` in ``serving.json``).

The server (``python/yunshu_engine/external_jobs.py``) is the one owner of this Mac's memory and GPU time: it says whether
a job fits beside what the server itself has promised, stops the job while a user's request is served, and ends it when
such a request needs its memory. gpuq keeps the order of its jobs, tells the server which one it wants to start, and
reads from the lease what happened to it. Without a server nothing starts.

A job's process stops itself before it runs a single command, gpuq asks for the lease in its name, and the grant continues
it: nothing is allocated before the server counts it.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from gpuq_jobs import _patch_job, _save_job, serving_ok
from gpuq_process import Pauser, _signal_tree, job_owned, proc_start, ps_stdout
from gpuq_serving import ServingGate, timing_job
from gpuq_state import _dlog, clock, paths

STOP_FIRST = "kill -STOP $$; "
# how long a started job may wait for the grant the server has just promised; then another job gets its turn
GRANT_S = 10.0
# a stopped job is continued by gpuq when the server that stopped it has been gone this long
ORPHAN_S = float(os.environ.get("GPUQ_LEASE_ORPHAN_S", 60))
# after no answer the server is asked again this much later
SILENT_S = 5.0
# a lease the server does not know (any more) while its process lives: this many looks in a row, since both change on their own
LOST_LOOKS = 3


class ServerGoneError(OSError):
    """The server does not answer, or not with a lease."""


class Ledger:
    """The lease routes of one server."""

    def __init__(self, url: str | None, key: str | None = None) -> None:
        self.url, self.key = url, key
        self._checked: dict[tuple, tuple[float, str | None]] = {}
        self._silent_at = float("-inf")

    def _call(self, method: str, path: str, body: dict | None = None, wait=0.0):
        """The answer, or None for a lease the server does not have. ``ValueError``: it refuses this job for good."""
        if not self.url:
            raise ServerGoneError("no server is configured")
        req = urllib.request.Request(
            self.url.rstrip("/") + "/v1/yunshu/leases" + path,
            method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        if self.key:
            req.add_header("Authorization", f"Bearer {self.key}")
        try:
            with urllib.request.urlopen(req, timeout=5 + wait) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            text = e.read()[:300].decode(errors="replace")
            if e.code == 404 and "Lease '" in text:
                return None  # else a server without these routes: it says nothing about the lease
            if e.code == 400:
                raise ValueError(text) from None
            raise ServerGoneError(f"{method} {path}: {e.code} {text}") from None
        except (OSError, ValueError) as e:
            raise ServerGoneError(f"{method} {path}: {e!r}") from None

    def blocker(self, job: dict, need_gb: float) -> str | None:
        """Why the server would not grant this job now: "mem", "idle", "server" (no answer), or None. Asked once a second
        for all jobs that need the same."""
        want = {
            "bytes": int(max(0.0, need_gb) * 1e9),
            "gpu": int(not serving_ok(job)),
            "quiet": int(timing_job(job)),
        }
        key = tuple(want.values())
        now = time.monotonic()
        at, why = self._checked.get(key, (float("-inf"), None))
        if now - at < 1.0:
            return why
        if now - self._silent_at < SILENT_S:
            return "server"  # a server that does not answer costs one wait, not one for each size
        try:
            said = self._call("GET", "/check?" + urllib.parse.urlencode(want))
            if said["never"]:
                return refuse(job, said["reason"])
            why = None if said["granted"] else "mem" if said["memory"] else "idle"
        except (ServerGoneError, ValueError, KeyError, TypeError):
            why = "server"
            self._silent_at = time.monotonic()
        self._checked[key] = (now, why)
        return why

    def ask(self, job: dict, pid: int, need_gb: float) -> dict:
        lease = self._call(
            "POST",
            "",
            {
                "label": (job.get("label") or job["id"])[:80],
                "bytes": int(max(0.0, need_gb) * 1e9),
                "pid": pid,
                "gpu": not serving_ok(job),
                "quiet": timing_job(job),
                "waits": True,
            },
        )
        if lease is None:
            raise ServerGoneError("this server has no job leases")
        return lease

    def get(self, lease_id: str, wait: float = 0.0, seen: str = "") -> dict | None:
        query = urllib.parse.urlencode({"wait": wait, "seen": seen}) if wait else ""
        return self._call("GET", f"/{lease_id}?{query}", wait=wait)

    def hold(self, lease_id: str, on: bool) -> dict | None:
        return self._call("PUT", f"/{lease_id}/hold?on={str(on).lower()}")

    def release(self, lease_id: str) -> None:
        self._call("DELETE", f"/{lease_id}")


def refuse(job: dict, why: str) -> str:
    """The server will never grant this job: it fails now, with the reason in its record and its log."""
    job.update(state="failed", rc=None, ended=clock.now(), error=why, starting=False)
    with open(paths.logs / f"{job['id']}.log", "a") as log:
        log.write(f"gpuq: refused by the server: {why}\n")
    _save_job(paths.jobs / f"{job['id']}.json", job)
    return "refused"


def ledger_of(gate: ServingGate) -> Ledger | None:
    """The server's ledger when the switch is on. One object per server, so its answers are kept between two polls."""
    if not gate.cfg.get("ledger"):
        return None
    urls = gate.cfg.get("urls") or [None]
    have = getattr(gate, "_ledger", None)
    if have is None or (have.url, have.key) != (urls[0], gate.cfg.get("api_key")):
        have = gate._ledger = Ledger(urls[0], gate.cfg.get("api_key"))  # type: ignore[attr-defined]
    return have


def _stopped(pid: int) -> bool:
    try:
        return (
            ps_stdout(["ps", "-o", "state=", "-p", str(pid)], timeout=5)
            .strip()
            .startswith("T")
        )
    except Exception:  # noqa: BLE001 - unknown is not stopped
        return False


def start(
    ledger: Ledger, job: dict, path: Path, pid: int, need_gb: float
) -> str | None:
    """The lease of a job whose process has just been started and stops itself. None when it runs; else why not, with the
    process gone and nothing allocated."""
    why, lease = "server", None
    end = time.monotonic() + GRANT_S
    # the grant continues the process: asked before it has stopped, that would come too early and it would sleep for good
    while not _stopped(pid) and time.monotonic() < end:
        time.sleep(0.02)
    try:
        if _stopped(pid):
            lease = ledger.ask(job, pid, need_gb)
            job["lease_id"] = lease["id"]
            _patch_job(path, lease_id=lease["id"], granting=True)
        while lease is not None and lease["state"] == "queued":
            left = end - time.monotonic()
            if left <= 0:
                break
            lease = ledger.get(lease["id"], wait=min(left, 5.0), seen=lease["mark"])
        # any other state came after a grant: a request has already taken the memory back. The job has run,
        # so it is followed like any job; put back in the queue it would run twice
        if lease is not None and lease["state"] != "queued":
            job["granting"] = False
            _patch_job(path, granting=False)
            _dlog("lease granted", job=job["id"], lease=lease["id"])
            return None
        why = "idle"
    except (ServerGoneError, ValueError) as e:
        if isinstance(e, ValueError):
            why = refuse(job, str(e))
        _dlog("no lease", job=job["id"], why=str(e))
    _signal_tree(pid, signal.SIGKILL)
    give_back(ledger, job)
    return why


def give_back(ledger: Ledger, job: dict) -> None:
    """The job has ended (the server sees that by itself, two seconds later) or must not start."""
    lease_id = job.get("lease_id")
    if lease_id:
        try:
            ledger.release(lease_id)
        except (ServerGoneError, ValueError) as e:
            _dlog("lease not released", job=job["id"], why=str(e))


class LeasePauser(Pauser):
    """The pause record of a job whose lease the server holds: the server sends the signals, gpuq reads them back."""

    def __init__(self, job: dict, path: Path, ledger: Ledger) -> None:
        super().__init__(job, path)
        self.ledger = ledger
        self.ended: str | None = None  # why the job must be queued again
        self.peak_gb = 0.0
        self.contended = False
        self._gone_since: float | None = None
        self._lost = 0
        self._holding = job.get("pause_reason") == "priority" and self.paused

    def _record(self, now: float, stopped: bool, reason: str) -> None:
        if stopped and not self.paused:
            self.pauses.append([now, None])
        elif not stopped and self.paused:
            self.pauses[-1][1] = now
        elif not stopped or self.job.get("pause_reason") == reason:
            return
        self.job["pause_reason"] = reason if stopped else None
        self._save()

    def pause(self, now: float, reason: str = "priority") -> None:
        """Another job of the queue goes first."""
        if self._holding:
            return
        try:
            lease = self.ledger.hold(self.job["lease_id"], True)
        except (ServerGoneError, ValueError):
            return  # not stopped, so not recorded; asked again at the next poll
        if lease is not None:
            self._holding = True
            self._record(now, True, reason)

    def resume(self, now: float) -> None:
        """The job is being ended: a stopped one could not act on the signal."""
        give_back(self.ledger, self.job)
        self._continue()
        self._record(now, False, "")

    def _continue(self) -> None:
        if job_owned(self.job):
            _signal_tree(self.job["pid"], signal.SIGCONT)

    def step(self, gate: ServingGate, serving_ok: bool, now: float) -> None:
        """What the server did to the job since the last poll."""
        try:
            if self._holding:
                self.ledger.hold(self.job["lease_id"], False)
                self._holding = False
            lease = self.ledger.get(self.job["lease_id"])
        except ServerGoneError as e:
            self._gone_since = self._gone_since or time.monotonic()
            # looked up, not remembered: the server may have died right after it stopped the job, before a poll saw that
            if time.monotonic() - self._gone_since >= ORPHAN_S and (
                self.paused or _stopped(self.job["pid"])
            ):
                print(f"gpuq: {self.job['id']} continued: {e}", file=sys.stderr)
                self._continue()
                self._record(now, False, "")
            return
        except ValueError:
            return
        self._gone_since = None
        state = lease["state"] if lease else "unknown"
        if state == "revoking" or (lease and lease["reason"] == "revoked"):
            self._end(lease)
            return
        if state != "granted":
            # its process may have ended a moment ago: then the caller sees that first
            self._lost += proc_start(self.job.get("pid")) == self.job.get("pid_start")
            if self._lost >= LOST_LOOKS:
                self.ended = "the server lost its lease"
            return
        self._lost = 0
        self.contended = self.contended or bool(lease["contended_at"])
        self._record(now, lease["stopped"], "serving")

    def _end(self, lease: dict) -> None:
        self.ended = _revoked_for(lease)
        # what the server measured to the last: our own samples are further apart
        self.peak_gb = float(lease.get("peak_bytes") or 0) / 1e9

    def revoked(self) -> bool:
        """Asked once when the process is gone: whether the server ended it."""
        if self.ended:
            return True
        try:
            lease = self.ledger.get(self.job["lease_id"])
        except (ServerGoneError, ValueError):
            return False
        if lease is None or (
            lease["state"] != "revoking" and lease["reason"] != "revoked"
        ):
            return False
        self._end(lease)
        return True


def _revoked_for(lease: dict) -> str:
    return lease.get("revoked_for") or "its memory was needed"


def pauser_for(job: dict, path: Path, gate: ServingGate) -> Pauser:
    """Who stops this job: the server when it holds a lease, whatever the switch says by now."""
    if not job.get("lease_id"):
        return Pauser(job, path)
    ledger = ledger_of(gate) or Ledger(
        (gate.cfg.get("urls") or [None])[0], gate.cfg.get("api_key")
    )
    return LeasePauser(job, path, ledger)


def contended(job: dict, pauser: Pauser, monitor) -> None:
    """A request was served beside a timing job: its numbers are void (the same mark as foreign CPU load)."""
    if getattr(pauser, "contended", False) and not job.get("lease_contended"):
        job["lease_contended"] = True
        monitor._latch(
            "request_served", "request_served", {"time": clock.now()}, clock.now()
        )
