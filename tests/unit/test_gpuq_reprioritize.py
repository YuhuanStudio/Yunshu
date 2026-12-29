"""gpuq reprioritize touches only pending jobs (a live run's queued cells take the new priority through it)."""

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEV = REPO / "scripts/dev"


def test_gpuq_reprioritize_only_touches_pending_jobs(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gpuq_reprio_test", DEV / "gpuq.py")
    q = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(q)
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    (jobs / "p.json").write_text('{"id": "p", "state": "pending", "priority": 0}')
    (jobs / "r.json").write_text('{"id": "r", "state": "running", "priority": 0}')

    assert q._reprioritize(jobs / "p.json", 3) is True
    assert q._read(jobs / "p.json")["priority"] == 3
    assert q._reprioritize(jobs / "r.json", 3) is False
    assert q._read(jobs / "r.json")["priority"] == 0


def test_reprioritize_explains_window_first_is_separate(tmp_path, monkeypatch, capsys):
    import sys

    spec = importlib.util.spec_from_file_location(
        "gpuq_reprio_message", DEV / "gpuq.py"
    )
    q = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(q)
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    (jobs / "p.json").write_text('{"id":"p","state":"pending","priority":0}')
    monkeypatch.setattr(q.paths, "jobs", jobs)
    monkeypatch.setattr(sys, "argv", ["gpuq", "reprioritize", "p", "10"])
    assert q.main() == 0
    text = capsys.readouterr().out
    assert "WINDOW_FIRST" in text and "does not" in text
    assert q._read(jobs / "p.json")["own_priority"] == 0
