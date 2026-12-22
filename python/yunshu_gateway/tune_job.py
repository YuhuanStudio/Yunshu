"""The background job behind ``POST /v1/yunshu/models/{id}/tune/spec``: ``yunshu tune spec`` run as a subprocess.

The tuner loads its own server per speculation mode, so it runs in a child process and the console only starts it, polls it and reads its
result. One job at a time (it uses the GPU); the job's output files live in a temporary directory and are removed when a new job starts.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from yunshu_engine import paths

_LOCK = threading.Lock()
_JOB: TuneJob | None = None
LOG_TAIL_LINES = 12


class TuneJob:
    def __init__(self, model_path: Path, args: list[str]):
        self.model_path = str(model_path)
        self.dir = Path(tempfile.mkdtemp(prefix="yunshu-tune-"))
        self.out = self.dir / "result.json"
        self.log = self.dir / "progress.log"
        self.started = time.time()
        self._stdout = open(self.out, "w")  # noqa: SIM115
        self._stderr = open(self.log, "w")  # noqa: SIM115
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-I",  # keep the inherited working directory off sys.path (splash 344c0999)
                "-m",
                "yunshu_cli",
                "tune",
                "spec",
                str(model_path),
                "--json",
                *args,
            ],
            stdout=self._stdout,
            stderr=self._stderr,
            env={**os.environ, "YUNSHU_CONSOLE": "0"},
            start_new_session=True,
        )
        remember(self.proc.pid)

    def state(self) -> str:
        code = self.proc.poll()
        if code is None:
            return "running"
        return "done" if code == 0 else "failed"

    def cancel(self) -> None:
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGKILL)

    def poll(self) -> dict[str, Any]:
        state = self.state()
        tail = (
            self.log.read_text(errors="replace").splitlines()[-LOG_TAIL_LINES:]
            if self.log.exists()
            else []
        )
        result: Any = None
        if state == "done":
            try:
                result = json.loads(self.out.read_text())
            except ValueError:
                state, result = "failed", None
        return {
            "state": state,
            "model_path": self.model_path,
            "elapsed_s": round(time.time() - self.started, 1),
            "progress": tail,
            "result": result,
        }


def record_path() -> Path:
    return paths.home() / "tune-running.json"


def remember(pid: int) -> None:
    """Note the job's process, so a server killed outright leaves something to end it by."""
    from yunshu_console.agent import orphans

    orphans.record(pid, record_path())


def sweep() -> int:
    """End the jobs a server that no longer runs left behind."""
    from yunshu_console.agent import orphans

    return orphans.sweep(record_path())


def current(model_path: Path) -> TuneJob | None:
    job = _JOB
    return job if job is not None and job.model_path == str(model_path) else None


def start(model_path: Path, args: list[str]) -> TuneJob:
    """Start the job; refuses (RuntimeError) while another is running."""
    global _JOB
    with _LOCK:
        if _JOB is not None and _JOB.state() == "running":
            raise RuntimeError("a speculation tuning job is already running")
        _JOB = TuneJob(model_path, args)
        return _JOB


def shutdown() -> None:
    """Kill the running job with its server: it has its own session, so nothing else ends it."""
    global _JOB
    with _LOCK:
        job, _JOB = _JOB, None
    if job is not None and job.state() == "running":
        job.cancel()
        with contextlib.suppress(subprocess.TimeoutExpired):
            job.proc.wait(5)
        from yunshu_console.agent import orphans

        orphans.forget(job.proc.pid, record_path())
