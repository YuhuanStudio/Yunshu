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
    d = {
        "id": jid,
        "label": jid,
        "state": "running",
        "quiet": True,
        "device": "m5",
        "pid": os.getpid(),
        "started": 1.0,
        **kw,
    }
    (gq / "jobs" / f"{jid}.json").write_text(json.dumps(d))


def test_only_a_running_quiet_m5_job_with_a_live_process_is_measuring(gq):
    job(gq, "t1")
    job(gq, "pending", state="pending")
    job(gq, "loud", quiet=False)
    job(gq, "m3", device="m3")
    job(gq, "dead", pid=2**22 + 7)
    assert [m["id"] for m in cpu_heavy.measuring(gq)] == ["t1"]


def test_strict_mode_waits_while_a_timing_job_measures_then_runs_and_is_registered_only_while_it_runs(
    gq,
):
    job(gq, "t1")
    waits = []

    def sleep(s):
        waits.append(s)
        if len(waits) == 3:  # the timing job ends
            (gq / "jobs" / "t1.json").write_text(
                json.dumps(
                    {"id": "t1", "state": "done", "quiet": True, "pid": os.getpid()}
                )
            )

    seen = {}

    def run(cmd):
        seen["holders"] = [h["label"] for h in cpu_heavy.holders(gq)]
        seen["cmd"] = cmd
        return 7

    rc = cpu_heavy.main(
        ["--wait-for-measuring", "--label", "pw", "--", "make", "heavy", "build"],
        sleep=sleep,
        run=run,
    )
    assert (
        rc == 7
        and len(waits) == 3
        and seen["holders"] == ["pw"]
        and seen["cmd"][-3:] == ["make", "heavy", "build"]
    )
    assert cpu_heavy.holders(gq) == [], (
        "the registration is removed when the command ends"
    )


def test_strict_mode_waiting_past_the_bound_exits_75_without_starting_the_command(gq):
    job(gq, "t1")
    ran = []
    rc = cpu_heavy.main(
        ["--wait-for-measuring", "--max-wait-min", "0", "--", "true"],
        sleep=lambda s: None,
        run=lambda c: ran.append(c) or 0,
    )
    assert rc == 75 and ran == []


def test_no_command_is_a_usage_error(gq):
    assert cpu_heavy.main(["--"]) == 2


def test_a_stale_holder_record_is_removed(gq):
    d = gq / "cpu-heavy"
    d.mkdir()
    (d / "x.json").write_text(json.dumps({"pid": 2**22 + 9, "label": "gone"}))
    (d / "y.json").write_text(json.dumps({"pid": os.getpid(), "label": "live"}))
    assert [h["label"] for h in cpu_heavy.holders(gq)] == ["live"] and not (
        d / "x.json"
    ).exists()


def test_the_shell_wrapper_runs_the_command_and_returns_its_status(gq):
    r = subprocess.run(
        [
            str(ROOT / "scripts/dev/cpu-heavy"),
            "--",
            sys.executable,
            "-c",
            "import sys; sys.exit(3)",
        ],
        env={**os.environ, "GPUQ_DIR": str(gq)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 3


def test_the_default_runs_at_once_even_while_a_timing_job_measures_niced_at_background_qos(
    gq,
):
    """The GPU must never idle for a frontend suite: no wait by default, the command runs niced and at background QoS."""
    job(gq, "t1")
    seen = {}
    rc = cpu_heavy.main(
        ["--", "make", "heavy", "build"],
        sleep=lambda s: pytest.fail("the default must not wait"),
        run=lambda c: seen.update(cmd=c) or 0,
    )
    assert (
        rc == 0
        and seen["cmd"][:2] == ["nice", "-n"]
        and seen["cmd"][-3:] == ["make", "heavy", "build"]
    )
    assert "taskpolicy" in seen["cmd"] or not cpu_heavy.shutil.which("taskpolicy")


class FakeGq:
    def __init__(self, rc=0, fail=None):
        self.rc, self.fail, self.submitted = rc, fail, []

    def submit(self, label, argv, **kw):
        if self.fail:
            raise self.fail
        self.submitted.append((label, argv, kw))
        return "job1"

    def wait(self, jid):
        return type("J", (), {"id": jid, "rc": self.rc})()

    def log_text(self, jid):
        return "timing pass log"


def test_a_playwright_suite_runs_a_background_rest_pass_then_the_timing_pass_as_a_quiet_gpuq_job(
    gq,
):
    """The console full suite failed its frame-rate specs on E-cores (171-175 frames vs 300); polling for a gap starved (47+ min, timing jobs back to back):
    the timing pass is a quiet 6 GB gpuq job at the caller's priority, so the scheduler slots it between timing jobs and it never overlaps one."""
    # a timing job is measuring: the rest pass does not care, the timing pass never polls for it
    job(gq, "t1")
    calls = []
    fake = FakeGq()
    rc = cpu_heavy.main(
        [
            "--label",
            "pw",
            "--priority",
            "5",
            "--",
            "node",
            "scripts/browser-shards.mjs",
            "3",
        ],
        sleep=lambda s: pytest.fail("no polling"),
        run=lambda cmd, env=None: calls.append((cmd, env["PLAYWRIGHT_PASS"])) or 0,
        gq=fake,
    )
    assert rc == 0 and [c[1] for c in calls] == ["rest"], (
        "only the rest pass runs locally"
    )
    assert calls[0][0][0] == "nice" and any(
        "browser-shards.mjs" in c for c in calls[0][0]
    ), "at background QoS, at once"
    ((label, argv, kw),) = fake.submitted
    assert (
        label.startswith("cpu-heavy-timing-")
        and argv[:2] == ["env", "PLAYWRIGHT_PASS=timing"]
        and argv[2] == "node"
    )
    assert (
        kw["quiet"] is True
        and kw["mem_gb"] == 6
        and kw["priority"] == 5
        and kw["timeout_min"] == 30.0
    )


def test_the_timing_pass_job_priority_timeout_and_exit_status_follow_the_caller(gq):
    fake = FakeGq(rc=4)
    rc = cpu_heavy.main(
        ["--priority", "3", "--timing-timeout-min", "12", "--", "playwright", "test"],
        run=lambda c, env=None: 0,
        gq=fake,
    )
    assert (
        rc == 4
        and fake.submitted[0][2]["priority"] == 3
        and fake.submitted[0][2]["timeout_min"] == 12.0
    )


def test_without_a_queue_the_timing_pass_falls_back_to_the_strict_wait(gq):
    job(gq, "t1")
    waits, calls = [], []

    def sleep(s):
        waits.append(s)
        if len(waits) == 2:
            (gq / "jobs" / "t1.json").write_text(
                json.dumps(
                    {"id": "t1", "state": "done", "quiet": True, "pid": os.getpid()}
                )
            )

    rc = cpu_heavy.main(
        ["--", "playwright", "test"],
        sleep=sleep,
        run=lambda c, env=None: calls.append(env["PLAYWRIGHT_PASS"]) or 0,
        gq=FakeGq(fail=RuntimeError("gpuq submit refused")),
    )
    assert rc == 0 and calls == ["rest", "timing"] and len(waits) == 2


def test_a_failure_in_either_pass_fails_the_run_and_no_split_runs_one_pass(gq):
    assert (
        cpu_heavy.main(
            ["--", "playwright", "test"],
            sleep=lambda s: None,
            run=lambda c, env=None: 0,
            gq=FakeGq(rc=3),
        )
        == 3
    )
    assert (
        cpu_heavy.main(
            ["--", "playwright", "test"],
            sleep=lambda s: None,
            run=lambda c, env=None: 5,
            gq=FakeGq(rc=0),
        )
        == 5
    )
    calls = []
    cpu_heavy.main(
        ["--no-split", "--", "playwright", "test"],
        sleep=lambda s: None,
        run=lambda c, env=None: calls.append(env) or 0,
    )
    assert calls == [None]


def test_a_command_that_already_chose_its_pass_runs_only_that_pass(gq, monkeypatch):
    """W-CONSOLE14: `cpu-heavy -- env PLAYWRIGHT_PASS=timing npx playwright test ...` ran the timing specs twice, once in the background rest pass (a blank page renders 5-10 fps
    there, every frame-count spec failed) and once as the gpuq timing job. A pass chosen by an env prefix or the inherited environment is honoured and never combined."""
    monkeypatch.delenv("PLAYWRIGHT_PASS", raising=False)
    local, fake = [], FakeGq()
    cmd = ["env", "PLAYWRIGHT_PASS=timing", "npx", "playwright", "test"]
    assert (
        cpu_heavy.main(
            ["--", *cmd], run=lambda c, env=None: local.append(c) or 0, gq=fake
        )
        == 0
    )
    assert (
        local == []
        and len(fake.submitted) == 1
        and fake.submitted[0][1][:2] == ["env", "PLAYWRIGHT_PASS=timing"]
    ), "timing goes only to the gpuq timing job"
    local, fake = [], FakeGq()
    assert (
        cpu_heavy.main(
            ["--", "env", "PLAYWRIGHT_PASS=rest", "npx", "playwright", "test"],
            run=lambda c, env=None: local.append((c, env["PLAYWRIGHT_PASS"])) or 0,
            gq=fake,
        )
        == 0
    )
    assert (
        [e for _, e in local] == ["rest"]
        and local[0][0][0] == "nice"
        and fake.submitted == []
    ), "rest goes only to the background pass"
    monkeypatch.setenv("PLAYWRIGHT_PASS", "timing")  # inherited
    fake = FakeGq()
    assert (
        cpu_heavy.main(
            ["--", "npx", "playwright", "test"],
            run=lambda c, env=None: pytest.fail("no background pass"),
            gq=fake,
        )
        == 0
        and len(fake.submitted) == 1
    )
    monkeypatch.setenv("PLAYWRIGHT_PASS", "all")
    assert (
        cpu_heavy.main(
            ["--", "npx", "playwright", "test"],
            run=lambda c, env=None: pytest.fail("refused"),
            gq=FakeGq(),
        )
        == 2
    ), "an unknown pass is refused"
    monkeypatch.delenv("PLAYWRIGHT_PASS")
    assert cpu_heavy.requested_pass(["make", "build"]) is None


def test_a_chosen_timing_pass_falls_back_to_the_strict_wait_without_a_queue(
    gq, monkeypatch
):
    monkeypatch.delenv("PLAYWRIGHT_PASS", raising=False)
    job(gq, "t1")
    waits, calls = [], []

    def sleep(s):
        waits.append(s)
        if len(waits) == 2:
            (gq / "jobs" / "t1.json").write_text(
                json.dumps(
                    {"id": "t1", "state": "done", "quiet": True, "pid": os.getpid()}
                )
            )

    rc = cpu_heavy.main(
        ["--", "env", "PLAYWRIGHT_PASS=timing", "playwright", "test"],
        sleep=sleep,
        run=lambda c, env=None: calls.append(env["PLAYWRIGHT_PASS"]) or 0,
        gq=FakeGq(fail=RuntimeError("down")),
    )
    assert rc == 0 and calls == ["timing"] and len(waits) == 2


def _beat_size(path):
    return path.stat().st_size if path.exists() else 0


def _stable(path, window=0.5, deadline=30.0):
    """True once the heartbeat file has not grown for ``window`` s (the burner is stopped); False if it keeps growing for ``deadline``."""
    import time

    end = time.monotonic() + deadline
    while time.monotonic() < end:
        before = _beat_size(path)
        time.sleep(window)
        if _beat_size(path) == before:
            return True
    return False


def _growing(path, deadline=30.0):
    import time

    before = _beat_size(path)
    end = time.monotonic() + deadline
    while time.monotonic() < end:
        time.sleep(0.2)
        if _beat_size(path) > before:
            return True
    return False


def test_a_timing_job_sees_the_cpu_heavy_burner_stopped_and_it_continues_afterwards(
    gq, tmp_path, monkeypatch
):
    """D9: background QoS is not quiet for a host-bound decode. While a timing job measures, the wrapper stops its command's process group and continues it when none does."""
    import threading

    beat, stop = tmp_path / "beat", tmp_path / "stop"
    code = f"import os,time\nf=open({str(beat)!r},'a')\nwhile not os.path.exists({str(stop)!r}):\n f.write('x'); f.flush(); time.sleep(.02)\n"
    busy: list = []
    monkeypatch.setattr(cpu_heavy, "measuring", lambda base=None: list(busy))
    (gq / "cpu-heavy").mkdir()
    out = {}
    t = threading.Thread(
        target=lambda: out.update(
            rc=cpu_heavy.run_managed(
                [sys.executable, "-c", code], base=gq, poll_s=0.1, label="burner"
            )
        )
    )
    t.start()
    try:
        assert _growing(beat), "the burner runs while no timing job measures"
        busy.append({"id": "t1", "label": "speed"})  # a timed job starts
        assert _stable(beat), "the burner was not stopped while the timing job measures"
        busy.clear()
        assert _growing(beat), "the burner did not continue after the timing job ended"
    finally:
        stop.touch()
        t.join(timeout=60)
    assert out["rc"] == 0
    hist = [
        json.loads(x)
        for x in (gq / "cpu-heavy" / "history.jsonl").read_text().splitlines()
    ]
    assert (
        hist[-1]["label"] == "burner"
        and hist[-1]["pauses"] == 1
        and hist[-1]["paused_s"] > 0
    )


def test_a_dead_wrapper_never_leaves_its_command_stopped(gq):
    """A wrapper killed with SIGKILL while it held its command stopped: the next look at the holder records continues the recorded group (and nothing else)."""
    import signal
    import time

    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )
    try:
        os.killpg(child.pid, signal.SIGSTOP)
        (gq / "cpu-heavy").mkdir(exist_ok=True)
        (gq / "cpu-heavy" / "9999999.json").write_text(
            json.dumps({"pid": 2**22 + 11, "label": "dead", "pgid": child.pid})
        )
        assert cpu_heavy.holders(gq) == []
        time.sleep(0.5)
        state = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(child.pid)], capture_output=True, text=True
        ).stdout.strip()
        assert state and not state.startswith("T"), (
            f"the orphaned group is still stopped ({state!r})"
        )
    finally:
        child.kill()
        child.wait()


@pytest.mark.parametrize(
    "filename",
    ["browser-shards.test.ts", "playwright-config.test.ts", "test:browser.test.ts"],
)
def test_serial_frontend_unit_files_are_not_playwright_commands(filename):
    assert not cpu_heavy.is_playwright(["node", "--test", f"frontend/tests/{filename}"])


@pytest.mark.parametrize(
    "cmd",
    [
        ["npx", "playwright", "test"],
        ["pnpm", "run", "test:browser"],
        ["node", "frontend/scripts/browser-shards.mjs"],
        ["/tmp/node_modules/.bin/playwright", "test"],
    ],
)
def test_real_browser_launchers_still_split(cmd):
    assert cpu_heavy.is_playwright(cmd)
