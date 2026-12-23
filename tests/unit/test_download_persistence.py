from pathlib import Path

from yunshu_gateway.downloads import DownloadRegistry, Job


def test_history_and_paused_jobs_survive_restart(tmp_path: Path):
    state = tmp_path / "downloads.json"
    registry = DownloadRegistry(state_path=state)
    done = registry.record_present("org/done", "/models/done")
    paused = Job("org/paused", "rev", ["*.json"], tmp_path / "model")
    paused.state = "paused"
    paused.finished = 123
    failed = Job("org/failed", None, None, None)
    failed.state, failed.error = "failed", "network"
    registry._jobs[paused.id] = paused
    registry._jobs[failed.id] = failed
    registry._save()
    restored = DownloadRegistry(state_path=state)
    assert restored.get(done.id).state == "done"
    assert restored.get(failed.id).error == "network"
    resumed = restored.get(paused.id)
    assert resumed.state == "paused"
    assert (resumed.revision, resumed.patterns, resumed.local_dir) == (
        "rev",
        ["*.json"],
        tmp_path / "model",
    )
    registry.shutdown()
    restored.shutdown()


def test_restored_paused_job_resumes_and_runs_completion(tmp_path: Path):
    class Hub:
        def list_files(self, repo, revision, patterns):
            return [("weights", 3)]

        def cache_dir(self):
            return tmp_path

        def download(self, repo, revision, patterns, local_dir, on_file, on_bytes):
            local_dir.mkdir()
            (local_dir / "weights").write_bytes(b"abc")
            return local_dir

    state = tmp_path / "downloads.json"
    first = DownloadRegistry(Hub(), state_path=state)
    job = Job("org/model", None, None, tmp_path / "model")
    job.state, job.finished = "paused", 123
    first._jobs[job.id] = job
    first._save()
    restored = DownloadRegistry(Hub(), state_path=state)
    completed = []
    resumed = restored.submit(
        "org/model", local_dir=tmp_path / "model", on_complete=completed.append
    )
    assert resumed.id == job.id
    assert resumed.wait(5)
    assert resumed.state == "done"
    assert completed == [resumed]
    first.shutdown()
    restored.shutdown()
