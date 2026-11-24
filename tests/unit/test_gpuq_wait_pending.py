"""gpuq wait/log on a pending job: isolated fake queue, never the live daemon."""

import importlib.util
import sys
import time
import types
from pathlib import Path

import pytest

DEV = Path(__file__).resolve().parents[2] / "scripts/dev"


@pytest.fixture
def q(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "gpuq_wait_pending_test", DEV / "gpuq.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.time = types.SimpleNamespace(**vars(time))
    monkeypatch.setattr(module.gpuq_views, "time", types.SimpleNamespace(**vars(time)))
    for name, path in (
        ("ROOT", tmp_path),
        ("JOBS", tmp_path / "jobs"),
        ("LOGS", tmp_path / "logs"),
    ):
        monkeypatch.setattr(module.paths, name.lower(), path)
        path.mkdir(exist_ok=True)
    monkeypatch.setattr(module, "_ensure_daemon", lambda: None)
    return module


def job(q, jid, **kw):
    data = {
        "id": jid,
        "label": jid,
        "state": "pending",
        "rc": None,
        "submitted": 1,
        "device": "m5",
        "cwd": str(q.paths.root),
        "cmd": ["true"],
        **kw,
    }
    q._write(q.paths.jobs / (jid + ".json"), data)
    return data


def test_log_of_pending_job_without_log_says_so(q, monkeypatch, capsys):
    job(q, "pend", state="pending")
    monkeypatch.setattr(sys, "argv", ["gpuq", "log", "pend"])
    assert q.main() == 0
    assert capsys.readouterr().out == "no log yet (job pending)\n"


def test_log_prints_existing_log(q, monkeypatch, capsys):
    job(q, "ran", state="done", rc=0)
    (q.paths.logs / "ran.log").write_text("hello\n")
    monkeypatch.setattr(sys, "argv", ["gpuq", "log", "ran"])
    assert q.main() == 0
    assert capsys.readouterr().out == "hello\n"


def test_wait_keeps_polling_behind_pending_job_until_it_finishes(
    q, monkeypatch, capsys
):
    job(q, "pend", state="pending")
    elapsed = [0.0]
    sleeps = []
    monkeypatch.setattr(q.gpuq_views.time, "monotonic", lambda: elapsed[0])

    def sleep(seconds):
        sleeps.append(seconds)
        elapsed[0] += seconds
        if len(sleeps) == 3:  # the long job ends; the queued job then runs and finishes
            job(q, "pend", state="done", rc=0)

    monkeypatch.setattr(q.gpuq_views.time, "sleep", sleep)
    assert q.wait(["pend"], max_seconds=2800) == 0
    assert len(sleeps) == 3
    assert "pend: done rc=0" in capsys.readouterr().out


def test_wait_expiry_is_nonzero_and_says_so(q, capsys):
    job(q, "pend", state="pending")
    assert q.wait(["pend"], max_seconds=0) == 2
    err = capsys.readouterr().err
    assert "--max-seconds elapsed" in err and "pend" in err


def test_cancelled_and_lost_are_terminal_for_wait(q, capsys):
    job(q, "gone", state="cancelled", rc=None)
    job(q, "lost", state="lost", rc=None)
    assert q.wait(["gone"], max_seconds=0) == 1
    assert q.wait(["lost"], max_seconds=0) == 1
    assert "--max-seconds" not in capsys.readouterr().err
