"""One daemon per machine: a second queue directory would run its jobs on the same GPU beside the first, unseen."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

GPUQ = Path(__file__).resolve().parents[2] / "scripts/dev/gpuq.py"


def _cli(tmp_path, queue, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPUQ")}
    env.update(
        GPUQ_DIR=str(tmp_path / queue),
        GPUQ_M3_IDLE_S="0",
        GPUQ_MACHINE_LOCK=str(tmp_path / "machine.lock"),
    )
    return subprocess.run(
        [sys.executable, str(GPUQ), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )


def _submit(tmp_path, queue, label="x"):
    return _cli(
        tmp_path, queue, "submit", "--label", label, "--mem-gb", "0", "--", "true"
    )


def test_a_second_queue_is_refused_and_leaves_no_job(tmp_path):
    lock = tmp_path / "machine.lock"
    first = tmp_path / "first"
    try:
        assert _submit(tmp_path, "first").returncode == 0
        end = time.time() + 60
        while time.time() < end and not (lock.exists() and lock.read_text().strip()):
            time.sleep(0.1)
        assert lock.read_text() == str(first.resolve())
        second = _submit(tmp_path, "second")
        assert second.returncode != 0
        assert (
            "not a dry run" in second.stderr and str(first.resolve()) in second.stderr
        )
        assert not list((tmp_path / "second").glob("jobs/*.json"))
        # the owner goes on; another label, the first job may still be running
        assert _submit(tmp_path, "first", "y").returncode == 0
    finally:
        pid = (first / "daemon.lock").read_text().strip()
        if pid:
            os.kill(int(pid), signal.SIGTERM)
