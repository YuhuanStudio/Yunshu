"""A timeout entered as seconds must not quietly reserve five days."""

import argparse
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def queue(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/dev"))
    monkeypatch.setenv("GPUQ_DIR", str(tmp_path / "queue"))
    monkeypatch.chdir(tmp_path)
    import gpuq

    q = importlib.reload(gpuq)
    monkeypatch.setattr(q, "_ensure_daemon", lambda: None)
    monkeypatch.setattr(q, "_daemon_running", lambda: True)
    monkeypatch.setattr(q, "_jobs", lambda: [])
    monkeypatch.setattr(q, "_archived_recent", lambda _: [])
    return q


@pytest.mark.parametrize(
    "value,minutes", [("90", 90), ("90m", 90), ("2h", 120), ("1.5h", 90), ("240m", 240)]
)
def test_timeout_units(queue, value, minutes):
    assert queue.timeout_minutes(value) == minutes


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "1s", "1d", ""])
def test_timeout_rejects_invalid_values(queue, value):
    with pytest.raises(argparse.ArgumentTypeError):
        queue.timeout_minutes(value)


def test_five_day_timeout_requires_confirmation_before_any_queue_access(
    queue, monkeypatch
):
    def unexpected():
        pytest.fail("invalid timeout reached the queue")

    monkeypatch.setattr(queue, "_daemon_running", unexpected)
    with pytest.raises(ValueError, match=r"7200 minutes = 120 hours.*--long"):
        queue.submit(["true"], "mistaken-seconds", 7200, -3)
    assert not queue.paths.jobs.exists()


def test_explicit_long_timeout_is_stored_and_echoed_in_hours(queue, capsys):
    jid = queue.submit(["true"], "intentional-long", 7200, -3, long=True)
    assert (
        json.loads((queue.paths.jobs / f"{jid}.json").read_text())["timeout_s"]
        == 7200 * 60
    )
    assert "timeout 120 hours" in capsys.readouterr().err


def test_four_hour_boundary_is_accepted(queue):
    jid = queue.submit(["true"], "four-hours", 240, -3)
    assert (
        json.loads((queue.paths.jobs / f"{jid}.json").read_text())["timeout_s"]
        == 4 * 3600
    )


def test_history_cannot_silently_extend_a_timeout_past_four_hours(queue, monkeypatch):
    monkeypatch.setattr(
        queue.gpuq_preflight,
        "learned_timeout",
        lambda *a, **kw: (5 * 3600, "raised from history"),
    )
    with pytest.raises(ValueError, match="5 hours.*--long"):
        queue.submit(["true"], "learned-long", 20, -3)
    assert not list(queue.paths.jobs.glob("*.json"))


@pytest.mark.parametrize("operation", ["submit", "run"])
def test_cli_passes_units_and_long_confirmation(queue, monkeypatch, operation):
    seen = []
    monkeypatch.setattr(queue, "submit", lambda *a, **kw: seen.append((a, kw)) or "job")
    monkeypatch.setattr(queue, "wait", lambda ids: 0)
    monkeypatch.setattr(
        sys, "argv", ["gpuq", operation, "--timeout", "5h", "--long", "--", "true"]
    )
    assert queue.main() == 0
    assert seen[0][0][2] == 300
    assert seen[0][1]["long"] is True


def test_verify_computed_minutes_explicitly_confirm_long_jobs(monkeypatch):
    from yunshu_verify import gpuq

    commands = []
    monkeypatch.setattr(
        gpuq.subprocess,
        "run",
        lambda cmd, **kw: (
            commands.append(cmd)
            or SimpleNamespace(returncode=0, stdout="job\n", stderr="")
        ),
    )
    monkeypatch.setattr(gpuq, "current_line", lambda: "test")
    q = gpuq.Gpuq(binary="gpuq")
    q.submit("long", ["true"], timeout_min=300, mem_gb=0)
    q.submit("normal", ["true"], timeout_min=120, mem_gb=0)
    assert commands[0][commands[0].index("--timeout") + 1] == "300m"
    assert "--long" in commands[0] and "--long" not in commands[1]
