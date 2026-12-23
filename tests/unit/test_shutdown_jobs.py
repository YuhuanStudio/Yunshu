"""Stopping the server ends the work it started elsewhere: the tuning subprocess and running downloads."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time

from yunshu_gateway import downloads, tune_job


def _sleeper() -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )


def test_shutdown_kills_the_tuning_job(monkeypatch):
    job = tune_job.TuneJob.__new__(tune_job.TuneJob)
    job.proc = _sleeper()
    monkeypatch.setattr(tune_job, "_JOB", job)
    try:
        tune_job.shutdown()
        assert job.proc.poll() is not None
        assert tune_job._JOB is None
    finally:
        job.proc.kill()


class _EndlessHub:
    """A download that only ends by being cancelled."""

    def __init__(self):
        self.started = threading.Event()

    def list_files(self, repo, revision, patterns):
        return [("w", 1)]

    def cache_dir(self):
        return "/"

    def download(self, repo, revision, patterns, local_dir, on_file, on_bytes):
        self.started.set()
        while True:
            on_bytes("w", 0)  # raises DownloadCancelledError once cancelled
            time.sleep(0.01)


def test_shutdown_stops_downloads_so_that_they_can_go_on(monkeypatch):
    """A stopped server leaves its downloads paused: the next one can resume them."""
    hub = _EndlessHub()
    registry = downloads.DownloadRegistry(hub)
    monkeypatch.setattr(registry, "_check_disk", lambda *a: None)
    monkeypatch.setattr(downloads, "_registry", registry)
    first, queued = registry.submit("a/b"), registry.submit("c/d")
    assert hub.started.wait(5)
    downloads.shutdown()
    assert first.wait(2) and queued.wait(2)
    assert (first.state, queued.state) == ("paused", "paused")
    # the next app in this process gets a working queue, not the closed one
    assert downloads.get_registry() is not registry


def test_a_job_left_by_a_killed_server_is_ended_at_the_next_start(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    proc = _sleeper()
    try:
        tune_job.remember(proc.pid)
        record = tune_job.record_path()
        rows = json.loads(record.read_text())
        rows[0]["owner"] = 2**22 + 12345  # a server that no longer exists
        record.write_text(json.dumps(rows))
        assert tune_job.sweep() == 1
        assert proc.wait(5) != 0
    finally:
        proc.kill()


def test_app_shutdown_runs_both(monkeypatch):
    from fastapi.testclient import TestClient

    from yunshu_gateway.main import create_app

    called = []
    monkeypatch.setattr(tune_job, "shutdown", lambda: called.append("tune"))
    monkeypatch.setattr(downloads, "shutdown", lambda: called.append("downloads"))
    with TestClient(create_app()):
        pass
    assert sorted(called) == ["downloads", "tune"]
