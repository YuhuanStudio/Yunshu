"""The GPU queue client: submit, wait, resolve requeues, cancel, reprioritize (the ``scripts/dev/gpuq`` command line, not its daemon).

Every GPU job of the verification system goes through it. ``wait`` never concludes from a cut-off wait; ``resolve`` follows a requeue.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

from . import REPO_ROOT, paths

MAIN_CHECKOUT = Path(paths.MAIN_CHECKOUT)


def default_gpuq_bin(repo_root: Path = REPO_ROOT, main: Path = MAIN_CHECKOUT) -> str:
    """The queue client of this tree; when the tree is gone (a merged worktree removed under a running session) the main checkout's."""
    own = repo_root / "scripts/dev/gpuq"
    return str(own if own.exists() else main / "scripts/dev/gpuq")


GPUQ_BIN = (
    os.environ.get("VERIFY_GPUQ") or os.environ.get("YV_GPUQ") or default_gpuq_bin()
)
TERMINAL = {"done", "failed", "timeout", "stalled", "cancelled", "lost"}


class InfraError(RuntimeError):
    """Something in the tool or the queue broke (exit 2), not a verdict about the candidate."""


class CancelledError(InfraError):
    """The operator cancelled a job in gpuq: the run stops without a verdict, and it is not an infrastructure failure."""


# ── gpuq client ──────────────────────────────────────────────────────────
class Job:
    def __init__(self, d: dict):
        self.d = d
        self.id = d.get("id", "")
        self.state = d.get("state", "")
        self.rc = d.get("rc")
        self.contended = bool(d.get("contended"))

    @property
    def terminal(self) -> bool:
        return self.state in TERMINAL


def gpuq_dir() -> Path:
    d = os.environ.get("GPUQ_DIR")
    if d:
        return Path(d)
    env = MAIN_CHECKOUT / "scripts/research/local.env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("GPUQ_DIR="):
                return Path(line.split("=", 1)[1].strip())
    raise InfraError("GPUQ_DIR is not set")


# a commit sha, or a submission stamp ``t<seconds>`` (the gate's unique suffix)
_SHA = re.compile(r"^(?:[0-9a-f]{7,12}|t\d{5,})$")
# the submitting checkout's branch, recorded in the job's env: a job from a pinned tree / snapshot still names its line
LINE_ENV = "YV_LINE"


def supersede_key(label: str) -> str:
    """A label without its commit shas (7-12 hex characters) and submission stamps: the same gate of the same model on another head has the same key.
    Config hashes (6 characters) stay in it, so a different configuration is a different gate."""
    return "-".join(t for t in label.split("-") if not _SHA.match(t))


def current_line() -> str:
    """The branch of the harness checkout that submits (the line these jobs belong to); "" when it is not a git checkout or HEAD is detached."""
    try:
        r = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    b = r.stdout.strip() if r.returncode == 0 else ""
    return "" if b == "HEAD" else b


PARENT_ENV = "GPUQ_PARENT_JOB"


def _submit_env(line: str) -> dict | None:
    """The environment of a submitted job: the branch (``YV_LINE``) and, when this process itself runs inside a gpuq job, that job's id
    (``GPUQ_PARENT_JOB``): the daemon cancels a child whose parent has ended in any way (no orphaned captures)."""
    extra = {}
    if line:
        extra[LINE_ENV] = line
    if parent := os.environ.get("GPUQ_JOB_ID"):
        extra[PARENT_ENV] = parent
    return {**os.environ, **extra} if extra else None


class Gpuq:
    gate: bool  # set by the release gate; read with getattr in submit

    def __init__(self, binary: str | None = None, jobs_dir: Path | None = None):
        self.bin = binary or GPUQ_BIN
        self._jobs_dir = jobs_dir

    @property
    def jobs_dir(self) -> Path:
        return self._jobs_dir or (gpuq_dir() / "jobs")

    def submit(
        self,
        label: str,
        argv: list[str],
        *,
        timeout_min: float,
        mem_gb: float,
        stall_min: float = 10,
        priority: int = 0,
        quiet: bool = False,
        out: Path | None = None,
        expect_complete: bool = False,
        cwd: Path | None = None,
        device: str = "",
        supersede: bool = False,
        workload: str = "",
        serving_ok: bool = False,
    ) -> str:
        """Queue one job. ``serving_ok``: runs beside production traffic (no idle gate, no serving pause); only for
        jobs whose result does not depend on timing. ``supersede``: a newer head replaces its own older gate, so after this job is queued every job
        of the same line (cwd) and the same label up to the commit shas that has not started is cancelled."""
        from . import harness

        # a command or flag the job's own tree cannot parse: refused now, not in the job
        if why := harness.job_refusal(argv):
            raise InfraError(why)
        cmd = [
            self.bin,
            "submit",
            "--label",
            label,
            "--timeout",
            f"{timeout_min}m",
            "--stall",
            str(stall_min),
            "--mem-gb",
            str(mem_gb),
            "--priority",
            str(priority),
        ]
        # Durations here are computed by the tool in minutes, not typed by somebody who may have taken the unit
        # for seconds: confirmed, so one that the queue raises from its history past 4 hours is not refused.
        cmd.append("--long")
        if timeout_min <= 10:
            # Preserve the declared short lane even when learned_timeout would
            # otherwise inflate this wrapper beyond ten minutes. gpuq --short
            # enforces the lane cap and kills an overrun.
            cmd.append("--short")
        if quiet:
            cmd.append("--quiet")
        if serving_ok:
            cmd.append("--serving-ok")
        if getattr(self, "gate", False):
            # a release-gate verdict job: no short job is interleaved ahead of it and it leads
            # its priority (2026-11-10: release 0.1.7's p2 gate stages waited 1-36 min each behind
            # interleaved p0/p1 shorts)
            cmd.append("--gate")
        if device:
            cmd += ["--device", device]
        if workload:
            cmd += ["--workload", workload]
        if out is not None:
            cmd += ["--out", str(out)]
            if expect_complete:
                cmd.append("--expect-complete")
        cmd += ["--", *argv]
        line = current_line()  # always recorded: gpuq status groups the queue by line
        r = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=str(cwd) if cwd else None,
            env=_submit_env(line),
        )
        text = (r.stdout + r.stderr).strip()
        if r.returncode != 0:
            raise InfraError(f"gpuq submit refused: {text[-600:]}")
        ids = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
        if not ids:
            raise InfraError(f"gpuq submit printed no job id: {text[-300:]}")
        jid = ids[-1].split()[-1]
        if supersede:
            for old in self.superseded_by(
                label, str(cwd) if cwd else os.getcwd(), jid, line
            ):
                self.cancel(old)
        return jid

    def superseded_by(
        self, label: str, cwd: str, new_id: str = "", line: str = ""
    ) -> list[str]:
        """Ids of the queued, not yet started jobs that ``label`` (submitted from ``cwd`` on branch ``line``) replaces. A job that recorded its line
        (``YV_LINE`` in its env) is matched by line, so a pinned snapshot tree of an older head (another cwd) is still the same line's; an older job
        without one is matched by cwd as before."""
        key, out = supersede_key(label), []
        for f in sorted(self.jobs_dir.glob("*.json")):
            try:
                d = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if d.get("id") == new_id or d.get("state") in TERMINAL or d.get("started"):
                continue
            theirs = (
                (d.get("env") or {}).get(LINE_ENV)
                if isinstance(d.get("env"), dict)
                else None
            )
            same_line = (theirs == line) if (line and theirs) else d.get("cwd") == cwd
            if (
                d.get("label") != label
                and supersede_key(d.get("label", "")) == key
                and same_line
            ):
                out.append(d["id"])
        return out

    def job(self, jid: str) -> Job:
        p = self.jobs_dir / f"{jid}.json"
        if not p.exists() and (self.jobs_dir / "archive" / f"{jid}.json").exists():
            # finished jobs older than GPUQ_ARCHIVE_DAYS moved there
            p = self.jobs_dir / "archive" / f"{jid}.json"
        for _ in range(5):
            try:
                return Job(json.loads(p.read_text()))
            except (OSError, ValueError):
                time.sleep(0.5)
        raise InfraError(f"job file unreadable: {p}")

    def resolve(self, jid: str) -> Job:
        """Follow a requeue (gpuq stops a backlog job for p>=0 work and queues a copy)."""
        j = self.job(jid)
        for _ in range(20):
            nxt = j.d.get("requeued_as")
            if not nxt:
                return j
            j = self.job(nxt)
        return j

    def wait(
        self, jid: str, max_seconds: int = 3000, progress=None, slice_s: int = 300
    ) -> Job:
        """Block until the job (or its requeued copy) is terminal. Never concludes from a cut-off wait.
        ``progress(job, waited_s)`` is called after every slice (``slice_s``) so a long queue wait is not silent."""
        t0 = time.monotonic()
        while True:
            j = self.resolve(jid)
            if j.terminal:
                return j
            if progress is not None:
                progress(j, time.monotonic() - t0)
            subprocess.run(
                [
                    self.bin,
                    "wait",
                    "--max-seconds",
                    str(min(max_seconds, slice_s) if progress else max_seconds),
                    j.id,
                ],
                capture_output=True,
            )

    def cancel(self, jid: str) -> None:
        subprocess.run([self.bin, "cancel", jid], capture_output=True)

    def reprioritize(self, jid: str, priority: int) -> bool:
        """True when a pending job took the new priority (a started job keeps its own)."""
        r = subprocess.run(
            [self.bin, "reprioritize", jid, str(priority)], capture_output=True
        )
        return r.returncode == 0

    def log_text(self, jid: str) -> str:
        """The whole job log (``gpuq log``), '' when the queue has none."""
        r = subprocess.run([self.bin, "log", jid], capture_output=True, text=True)
        return r.stdout

    def log_tail(self, jid: str, n: int = 12) -> str:
        r = subprocess.run([self.bin, "log", jid], capture_output=True, text=True)
        return "\n".join((r.stdout + r.stderr).strip().splitlines()[-n:])
