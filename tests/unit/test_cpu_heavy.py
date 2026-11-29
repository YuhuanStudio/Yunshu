"""scripts/dev/cpu-heavy: a CPU-heavy command waits for a running timing job; a timing job waits (bounded) for a registered holder."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "dev"))

import cpu_heavy  # noqa: E402


@pytest.fixture
def gq(tmp_path, monkeypatch):
    (tmp_path / "jobs").mkdir()
    monkeypatch.setenv("GPUQ_DIR", str(tmp_path))
    return tmp_path


def job(gq, jid, **kw):
    d = {"id": jid, "label": jid, "state": "running", "quiet": True, "device": "m5", "pid": os.getpid(), "started": 1.0, **kw}
    (gq / "jobs" / f"{jid}.json").write_text(json.dumps(d))


def test_only_a_running_quiet_m5_job_with_a_live_process_is_measuring(gq):
    job(gq, "t1")
    job(gq, "pending", state="pending")
    job(gq, "loud", quiet=False)
    job(gq, "m3", device="m3")
    job(gq, "dead", pid=2**22 + 7)
    assert [m["id"] for m in cpu_heavy.measuring(gq)] == ["t1"]


def test_strict_mode_waits_while_a_timing_job_measures_then_runs_and_is_registered_only_while_it_runs(gq):
    job(gq, "t1")
    waits = []

    def sleep(s):
        waits.append(s)
        if len(waits) == 3:  # the timing job ends
            (gq / "jobs" / "t1.json").write_text(json.dumps({"id": "t1", "state": "done", "quiet": True, "pid": os.getpid()}))

    seen = {}

    def run(cmd):
        seen["holders"] = [h["label"] for h in cpu_heavy.holders(gq)]
        seen["cmd"] = cmd
        return 7

    rc = cpu_heavy.main(["--wait-for-measuring", "--label", "pw", "--", "make", "heavy", "build"], sleep=sleep, run=run)
    assert rc == 7 and len(waits) == 3 and seen["holders"] == ["pw"] and seen["cmd"][-3:] == ["make", "heavy", "build"]
    assert cpu_heavy.holders(gq) == [], "the registration is removed when the command ends"


def test_strict_mode_waiting_past_the_bound_exits_75_without_starting_the_command(gq):
    job(gq, "t1")
    ran = []
    rc = cpu_heavy.main(["--wait-for-measuring", "--max-wait-min", "0", "--", "true"], sleep=lambda s: None, run=lambda c: ran.append(c) or 0)
    assert rc == 75 and ran == []


def test_no_command_is_a_usage_error(gq):
    assert cpu_heavy.main(["--"]) == 2


def test_a_stale_holder_record_is_removed(gq):
    d = gq / "cpu-heavy"
    d.mkdir()
    (d / "x.json").write_text(json.dumps({"pid": 2**22 + 9, "label": "gone"}))
    (d / "y.json").write_text(json.dumps({"pid": os.getpid(), "label": "live"}))
    assert [h["label"] for h in cpu_heavy.holders(gq)] == ["live"] and not (d / "x.json").exists()


def test_the_shell_wrapper_runs_the_command_and_returns_its_status(gq):
    r = subprocess.run([str(ROOT / "scripts/dev/cpu-heavy"), "--", sys.executable, "-c", "import sys; sys.exit(3)"], env={**os.environ, "GPUQ_DIR": str(gq)}, capture_output=True, text=True, timeout=60)
    assert r.returncode == 3


def test_the_default_runs_at_once_even_while_a_timing_job_measures_niced_at_background_qos(gq):
    """The GPU must never idle for a frontend suite: no wait by default, the command runs niced and at background QoS."""
    job(gq, "t1")
    seen = {}
    rc = cpu_heavy.main(["--", "make", "heavy", "build"], sleep=lambda s: pytest.fail("the default must not wait"), run=lambda c: seen.update(cmd=c) or 0)
    assert rc == 0 and seen["cmd"][:2] == ["nice", "-n"] and seen["cmd"][-3:] == ["make", "heavy", "build"]
    assert "taskpolicy" in seen["cmd"] or not cpu_heavy.shutil.which("taskpolicy")


def test_a_playwright_suite_runs_as_a_background_rest_pass_then_a_strict_normal_priority_timing_pass(gq):
    """The console full suite failed its frame-rate and layout-stability specs on E-cores (171-175 frames vs 300): those specs run at normal priority, never beside a GPU timing job."""
    job(gq, "t1")
    calls, waits = [], []

    def sleep(s):
        waits.append(s)
        if len(waits) == 2:  # the timing job ends while the timing pass is waiting
            (gq / "jobs" / "t1.json").write_text(json.dumps({"id": "t1", "state": "done", "quiet": True, "pid": os.getpid()}))

    def run(cmd, env=None):
        calls.append((cmd, (env or {}).get("PLAYWRIGHT_PASS"), len(waits)))
        return 0

    rc = cpu_heavy.main(["--label", "pw", "--", "node", "scripts/browser-shards.mjs", "3"], sleep=sleep, run=run)
    assert rc == 0 and [c[1] for c in calls] == ["rest", "timing"]
    rest, timing = calls
    assert rest[0][0] == "nice" and any("browser-shards.mjs" in c for c in rest[0]) and rest[2] == 0, "the rest pass starts at once, at background QoS"
    assert timing[0][0] == "node" and "nice" not in timing[0] and "taskpolicy" not in timing[0], "the timing pass runs at normal priority"
    assert timing[2] == 2, "and only after the measuring wait"


def test_a_failure_in_either_pass_fails_the_run_and_no_split_runs_one_pass(gq):
    rcs = iter([0, 3])
    assert cpu_heavy.main(["--", "playwright", "test"], sleep=lambda s: None, run=lambda c, env=None: next(rcs)) == 3
    rcs = iter([5, 0])
    assert cpu_heavy.main(["--", "playwright", "test"], sleep=lambda s: None, run=lambda c, env=None: next(rcs)) == 5
    calls = []
    cpu_heavy.main(["--no-split", "--", "playwright", "test"], sleep=lambda s: None, run=lambda c, env=None: calls.append(env) or 0)
    assert calls == [None]


def test_the_timing_pass_exits_75_when_a_timing_job_keeps_measuring(gq):
    job(gq, "t1")
    calls = []
    rc = cpu_heavy.main(["--max-wait-min", "0", "--", "playwright", "test"], sleep=lambda s: None, run=lambda c, env=None: calls.append(env["PLAYWRIGHT_PASS"]) or 0)
    assert rc == 75 and calls == ["rest"], "the rest pass ran; the timing pass never overlapped the measurement"
