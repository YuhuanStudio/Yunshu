"""Q02: isolated CPU contention samples, admission and benchmark contracts."""

import importlib.util
import io
import json
import os
import sys
import time
import types
from pathlib import Path

import pytest

from tests.support.harness_path import harness_path
from yunshu_verify import paths as _vpaths

REPO = Path(__file__).resolve().parents[2]
DEV = REPO / "scripts/dev"
sys.path.insert(0, str(DEV))


@pytest.fixture(autouse=True)
def _fixed_threshold(monkeypatch):
    # The default scales with the machine's core count; these tests pin 150%.
    monkeypatch.setenv("GPUQ_CPU_THRESHOLD", "150")
    monkeypatch.setitem(helper().DEFAULTS, "threshold_pct", 150.0)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # A private clock: patching sleep/monotonic on the shared time module would also patch other threads.
    module.time = types.SimpleNamespace(**vars(time))
    return module


@pytest.fixture(autouse=True)
def _memory_evidence(monkeypatch):
    # These legacy CPU tests use synthetic PIDs. Memory policy has its own tests.
    h = helper()
    original = h.ContentionMonitor.__init__

    def init(self, *a, **kw):
        original(self, *a, **kw)
        self.sampler.owned = {10}

    monkeypatch.setattr(h.ContentionMonitor, "__init__", init)
    monkeypatch.setattr(h, "host_available_bytes", lambda: 100_000_000_000)
    # The host's own swap counter (vm_stat) is not a fixture: on a swapping helper the fixture-driven CPU tests latched ('.r1', ['swap'], 8.0) (D10). A test of swap sets its own reader.
    # the vm_stat parser itself is tested below
    monkeypatch.setattr(h, "real_swapout_bytes", h.swapout_bytes, raising=False)
    monkeypatch.setattr(h, "swapout_bytes", lambda: 0)
    monkeypatch.setattr(
        h,
        "process_memory",
        lambda pid: dict(pid=pid, start=1, pageins=0, swapped_bytes=0, regions=1),
    )


@pytest.fixture
def q(tmp_path, monkeypatch):
    m = load("gpuq_cpu_test", DEV / "gpuq.py")
    for name in ("ROOT", "JOBS", "LOGS"):
        path = tmp_path if name == "ROOT" else tmp_path / name.lower()
        path.mkdir(exist_ok=True)
        monkeypatch.setattr(m.paths, name.lower(), path)
    monkeypatch.setattr(m, "_ensure_daemon", lambda: None)
    return m


def helper():
    import gpuq_contention

    return gpuq_contention


def sample(cpu, t=0):
    return dict(
        time=t, since=t - 2, foreign_cpu_pct=cpu, load_1m=3, load_5m=2, top_cpu=[]
    )


def test_cpu_sampler_excludes_descendants_and_orphaned_group_members(monkeypatch):
    h = helper()
    outputs = iter(
        [
            "10 1 10 0 90 0:01.00 /bin/job\n11 10 10 0 80 0:02.00 /bin/child\n"
            "12 1 10 0 70 0:03.00 /bin/orphan\n20 1 20 0 25 0:01.00 /app/next dev\n",
            "10 1 10 0 90 0:02.00 /bin/job\n11 10 10 0 80 0:03.00 /bin/child\n"
            "12 1 10 0 70 0:04.00 /bin/orphan\n20 1 20 0 25 0:05.00 /app/next dev\n",
        ]
    )
    monkeypatch.setattr(h, "process_snapshot", lambda: next(outputs))
    monkeypatch.setattr(h.os, "getloadavg", lambda: (4, 3, 2))
    s = h.CpuSampler()
    assert s.sample(10, now=100)["foreign_cpu_pct"] == 25
    row = s.sample(10, now=102)
    assert row["foreign_cpu_pct"] == 200  # interval CPU, not lifetime ps %CPU
    assert row["top_cpu"] == [dict(pid=20, name="next dev", cpu_pct=200)]
    assert (row["load_1m"], row["load_5m"]) == (4, 3)


def test_quiet_gate_requires_continuous_window_and_has_bounded_wait(q):
    h = helper()
    gate = h.QuietGate()
    job = dict(
        priority=0,
        quiet=True,
        env={},
        contention_config=dict(threshold_pct=150, window_s=20, max_wait_s=60),
    )
    assert gate.blocked(job, sample(50, 100), 100)
    assert gate.blocked(job, sample(200, 119), 119)
    assert gate.blocked(job, sample(50, 120), 120)
    for now in range(122, 140, 2):
        assert gate.blocked(job, sample(50, now), now)
    assert not gate.blocked(job, sample(50, 140), 140)
    other = dict(
        priority=0, quiet=True, env={}, contention_config=job["contention_config"]
    )
    assert gate.blocked(other, sample(500, 100), 100)
    for now in range(102, 160, 2):
        assert gate.blocked(other, sample(500, now), now)
    assert not gate.blocked(other, sample(500, 160), 160)
    assert other["quiet_timeout"] is True
    assert not gate.blocked(dict(priority=-1), sample(500, 100), 100)
    assert gate.blocked(dict(priority=-1, quiet=True), sample(500, 100), 100)


def test_submit_quiet_cli_and_configuration(q, monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gpuq",
            "submit",
            "--quiet",
            "--priority",
            "-1",
            "--cpu-threshold",
            "80",
            "--quiet-window",
            "4",
            "--quiet-max-wait",
            "9",
            "--",
            "true",
        ],
    )
    assert q.main() == 0
    data = q._read(q.paths.jobs / (capsys.readouterr().out.strip() + ".json"))
    assert data["quiet"]
    assert data["contention_config"] == dict(
        measure_pct=25.0 * (os.cpu_count() or 8),
        host_swap_mb=1073.741824,
        memory_floor_mb=4096.0,
        threshold_pct=80,
        window_s=4,
        max_wait_s=9,
        sample_s=30,
        foreign_model_cpu_pct=15,
        swap_mb=64,
        foreign_mean_pct=150.0,
        proc_pct=100.0,
        proc_window_s=10.0,
    )


def test_cpu_gate_integrates_serial_and_priority_admission(q, monkeypatch):
    h = helper()
    gate = q.ServingGate()
    gate.cpu = h.QuietGate()
    monkeypatch.setattr(gate.cpu, "sample", lambda now: sample(500, now))
    monkeypatch.setattr(q.gpuq_policy, "free_memory_gb", lambda: 100)
    job = dict(id="perf", priority=0, quiet=True, mem_gb=0, env={})
    assert q.gpuq_policy._blocker(job, gate) == "cpu"
    assert q.gpuq_policy._preempt_blocker(job, gate) == "cpu"


def test_monitor_marks_midrun_contamination_and_keeps_stats(q, monkeypatch):
    h = helper()
    job = dict(id="monitor", state="running", priority=0, quiet=True, env={}, pid=123)
    path = q.paths.jobs / "monitor.json"
    q._write(path, {**job, "cancel": True})
    monitor = h.ContentionMonitor(job, path, q.paths.logs, q._write, q._read)
    rows = iter([sample(50, 100), sample(250, 130), sample(20, 160)])
    monkeypatch.setattr(monitor.sampler, "sample", lambda *a, **kw: next(rows))
    monitor.record("start", 100)
    monitor.record("periodic", 130)
    monitor.record("end", 160)
    data = q._read(path)
    assert data["cancel"]
    assert job["contended"]
    assert job["foreign_cpu_max_pct"] == 250
    assert job["foreign_cpu_mean_pct"] == pytest.approx(320 / 3)
    assert [r["phase"] for r in data["cpu_samples"]] == ["start", "periodic", "end"]
    flag = json.loads((q.paths.logs / "monitor.contention.json").read_text())
    assert flag["contended"] and flag["events"] == [[128, 130]]
    assert "foreign CPU" in monitor.summary()


def test_runner_exports_flag_and_logs_start_end_without_touching_daemon(q, monkeypatch):
    h = helper()
    monkeypatch.setattr(h.CpuSampler, "sample", lambda *a, **kw: sample(200))
    jid = q.submit(
        [
            sys.executable,
            "-c",
            "import os,json; print(json.load(open(os.environ['GPUQ_CONTENTION_FILE']))['contended'])",
        ],
        "cpu",
        1,
        0,
    )
    path = q.paths.jobs / (jid + ".json")
    job = q._read(path)
    q._run_one(job, path)
    assert job["contended"] and job["state"] == "done" and job["rc"] == 0
    assert [r["phase"] for r in job["cpu_samples"]] == ["start", "end"]
    log = (q.paths.logs / (jid + ".log")).read_text()
    assert "True" in log and "foreign CPU" in log


def test_wait_contended_perf_is_separate_from_failure(q, capsys):
    for jid, kw in [
        ("perf", dict(priority=0, quiet=True)),
        ("audit", dict(priority=-1)),
        ("quiet", dict(priority=-1, quiet=True)),
    ]:
        q._write(
            q.paths.jobs / (jid + ".json"),
            dict(id=jid, state="done", rc=0, contended=True, **kw),
        )
    assert q.wait(["perf"], 0) == 3
    assert "perf: contended rc=0" in capsys.readouterr().out
    assert q.wait(["audit"], 0) == 0
    assert q.wait(["quiet"], 0) == 3
    q._patch_job(q.paths.jobs / "perf.json", rc=1, state="failed")
    assert q.wait(["perf"], 0) == 1


def test_digest_contended_is_distinct_and_flagged_for_perf(q):
    gd = load("digest_cpu_test", DEV / "gpuq_digest.py")
    for jid, priority in [("perf", 0), ("audit", -1)]:
        q._write(
            q.paths.jobs / (jid + ".json"),
            dict(
                id=jid,
                label=jid,
                state="done",
                rc=0,
                ended=10,
                started=1,
                contended=True,
                priority=priority,
            ),
        )
    res = gd.collect(q.paths.root, 0, 20)
    assert res["families"]["perf"][0]["state"] == "contended"
    assert res["families"]["audit"][0]["state"] == "contended"
    assert [e["id"] for e in res["problems"]] == ["perf"]


def test_contention_reader_uses_attempt_window_and_fails_closed(tmp_path, monkeypatch):
    h = helper()
    flag = tmp_path / "cpu.json"
    monkeypatch.setenv("GPUQ_CONTENTION_FILE", str(flag))
    flag.write_text(json.dumps(dict(contended=True, events=[[100, 120]])))
    assert h.was_contended(110, 130)
    assert not h.was_contended(121, 130)
    assert h.was_contended()
    flag.write_text("invalid")
    assert h.was_contended(121, 130)
    monkeypatch.delenv("GPUQ_CONTENTION_FILE")
    assert not h.was_contended()


def test_tfbench_and_gate_rows_include_contention(tmp_path, monkeypatch):
    flag = tmp_path / "cpu.json"
    flag.write_text(json.dumps(dict(contended=True, events=[[0, 1e12]])))
    monkeypatch.setenv("GPUQ_CONTENTION_FILE", str(flag))
    tf = load("tf_cpu_test", harness_path("tfbench.py"))
    out = io.StringIO()
    tf.emit(out, kind="decode", tps=90)
    assert json.loads(out.getvalue())["contended"] is True
    gc = load("gate_cpu_test", REPO / "scripts/release/gate_checks.py")
    results = tmp_path / "gate.jsonl"
    gc.Results(results).add("check", "PASS")
    assert json.loads(results.read_text())["contended"] is True


@pytest.mark.parametrize(
    "rows,expected",
    [
        (
            [
                dict(status="FAIL", same_text=True, contended=True),
                dict(status="PASS", same_text=True, contended=False),
            ],
            "PASS",
        ),
        (
            [
                dict(status="FAIL", same_text=True, contended=True),
                dict(status="FAIL", same_text=True, contended=False),
            ],
            "FAIL",
        ),
        ([dict(status="FAIL", same_text=True, contended=True)] * 2, "CONTENDED"),
        ([dict(status="FAIL", same_text=False, contended=True)], "FAIL"),
        (
            [
                dict(
                    status="PASS",
                    same_text=False,
                    text_check="sane",
                    text_sane=True,
                    contended=False,
                )
            ],
            "PASS",
        ),
        (
            [
                dict(
                    status="PASS",
                    same_text=False,
                    text_check="recorded",
                    contended=False,
                )
            ],
            "PASS",
        ),
        (
            [
                dict(
                    status="PASS",
                    same_text=False,
                    text_check="sane",
                    text_sane=False,
                    contended=False,
                )
            ],
            "FAIL",
        ),
        ([dict(status="ERROR", contended=True)], "FAIL"),
    ],
)
def test_gate_retries_contended_ratio_once(tmp_path, rows, expected):
    h = helper()
    calls = []

    def run():
        calls.append(1)
        return rows[len(calls) - 1]

    result = h.server_path_attempts(run)
    assert result["status"] == expected
    assert len(calls) == len(rows)
    assert len(result["attempts"]) == len(rows)


def test_max_wait_is_visible_in_record_even_if_instantaneous_cpu_drops(q, monkeypatch):
    h = helper()
    jid = q.submit(["true"], "maxwait", 1, 0, quiet=True)
    path = q.paths.jobs / (jid + ".json")
    job = q._read(path)
    job["quiet_timeout"] = True
    monkeypatch.setattr(h.CpuSampler, "sample", lambda *a, **kw: sample(20, 100))
    q._run_one(job, path)
    assert job["contended"]
    assert q.wait([jid], 0) == 3


def test_daemon_persists_quiet_window_across_job_reload(q, monkeypatch):
    h = helper()
    jid = q.submit(["true"], "admission", 1, 0, quiet=True, cpu_config=dict(window_s=4))
    path = q.paths.jobs / (jid + ".json")
    ticks = [100.0]
    gate = q.ServingGate()
    gate.cpu = h.QuietGate()
    monkeypatch.setattr(q.clock, "now", lambda: ticks[0])
    monkeypatch.setattr(gate.cpu, "sample", lambda now: sample(20, now))
    assert q.gpuq_policy._blocker(q._read(path), gate) == "cpu"
    ticks[0] = 103
    assert q.gpuq_policy._blocker(q._read(path), gate) == "cpu"
    ticks[0] = 104
    job = q._read(path)
    assert q.gpuq_policy._blocker(job, gate) is None
    assert job["quiet_since"] == 100


def test_cpu_sampling_failure_is_contended_and_does_not_wedge_queue(q, monkeypatch):
    h = helper()

    def fail():
        raise OSError("ps unavailable")

    monkeypatch.setattr(h, "process_snapshot", fail)
    jid = q.submit(["true"], "unknowncpu", 1, 0)
    job = q._read(q.paths.jobs / (jid + ".json"))
    q._run_one(job, q.paths.jobs / (jid + ".json"))
    assert job["state"] == "done" and job["contended"]
    assert job["foreign_cpu_mean_pct"] is None
    assert "ps unavailable" in job["cpu_samples"][0]["error"]


def test_gate_summary_distinguishes_contended_from_failure(tmp_path, capsys):
    from types import SimpleNamespace

    gc = load("gate_summary_cpu_test", REPO / "scripts/release/gate_checks.py")
    path = tmp_path / "rows.jsonl"
    rows = gc.Results(path)
    rows.add("ratio", "CONTENDED", contended=True)
    assert gc.summary(SimpleNamespace(results=path)) == 3
    assert "GATE: CONTENDED" in capsys.readouterr().out
    rows.add("text", "FAIL", contended=True)
    assert gc.summary(SimpleNamespace(results=path)) == 1


def test_checker_cli_runs_retry_and_preserves_both_attempts(
    tmp_path, monkeypatch, capsys
):
    checker = load(
        "server_path_cpu_test", REPO / "scripts/release/check_server_path.py"
    )
    rows = iter(
        [
            dict(status="FAIL", same_text=True, contended=True),
            dict(status="PASS", same_text=True, contended=False),
        ]
    )
    calls = []
    monkeypatch.setattr(checker, "measure", lambda _: next(rows))
    monkeypatch.setattr(checker, "wait_for_quiet", lambda pid: calls.append(pid))
    path = tmp_path / "result.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check",
            "--url",
            "http://localhost:18990",
            "--model",
            "fake",
            "--retry-contended",
            "--output",
            str(path),
        ],
    )
    assert checker.main() == 0
    summary = json.loads(path.read_text())
    assert summary["status"] == "PASS" and len(summary["attempts"]) == 2
    assert calls == [os.getpgrp()]
    assert json.loads(capsys.readouterr().out)["contended"] is False


def test_admission_sample_does_not_include_prestart_contention(q, monkeypatch):
    h = helper()
    jid = q.submit(["true"], "quiet-start", 1, 0)
    path = q.paths.jobs / (jid + ".json")
    job = q._read(path)
    # Admission's interval was quiet after earlier CPU saturation. ps's first
    # estimate alone still includes that old load; don't contaminate the start.
    job["cpu_admission_sample"] = sample(20, 100)
    rows = iter([sample(250, 100), sample(20, 101)])
    monkeypatch.setattr(h.CpuSampler, "sample", lambda *a, **kw: next(rows))
    q._run_one(job, path)
    assert not job["contended"]
    assert job["cpu_samples"][0]["foreign_cpu_pct"] == 20


def test_sampler_does_not_hide_foreign_reuse_of_an_exited_child_pid(monkeypatch):
    h = helper()
    outputs = iter(
        [
            "10 1 10 0 0 0:00.00 /bin/job\n11 10 10 0 80 0:01.00 /bin/child\n",
            "10 1 10 0 0 0:00.00 /bin/job\n",
            "10 1 10 0 0 0:00.00 /bin/job\n11 1 11 0 80 0:01.00 /bin/next\n",
        ]
    )
    monkeypatch.setattr(h, "process_snapshot", lambda: next(outputs))
    sampler = h.CpuSampler()
    assert sampler.sample(10, 100)["foreign_cpu_pct"] == 0
    assert sampler.sample(10, 102)["foreign_cpu_pct"] == 0
    assert sampler.sample(10, 104)["foreign_cpu_pct"] == 50


def test_runner_exports_saved_cpu_threshold_to_harness(q, monkeypatch):
    h = helper()
    monkeypatch.setattr(h.CpuSampler, "sample", lambda *a, **kw: sample(20, 100))
    jid = q.submit(
        [
            sys.executable,
            "-c",
            "import os; print(os.environ['GPUQ_CPU_THRESHOLD'], os.environ['GPUQ_QUIET_WINDOW_S'])",
        ],
        "cfg-env",
        1,
        0,
        cpu_config=dict(threshold_pct=55, window_s=8),
    )
    path = q.paths.jobs / (jid + ".json")
    q._run_one(q._read(path), path)
    assert "55 8" in (q.paths.logs / (jid + ".log")).read_text()


def test_adopted_pre_q02_job_is_untrustworthy_without_restarting_live_daemon(
    q, monkeypatch
):
    h = helper()
    monkeypatch.setattr(h.CpuSampler, "sample", lambda *a, **kw: sample(20, 100))
    monkeypatch.setattr(q, "job_alive", lambda _: False)
    jid = "pre-q02"
    path = q.paths.jobs / (jid + ".json")
    job = dict(id=jid, pid=123, state="running", started=90, priority=0, quiet=True)
    q._write(path, job)
    (q.paths.logs / (jid + ".rc")).write_text("0")
    q._adopt(job, path)
    assert job["adopted"] and job["contended"] and job["state"] == "done"
    assert "unmonitored_before_adoption" in job["contention_reasons"]
    assert q.wait([jid], 0) == 3


def test_top_cpu_truncation_does_not_truncate_foreign_cpu_sum(monkeypatch):
    h = helper()
    monkeypatch.setattr(
        h,
        "process_snapshot",
        lambda: "\n".join(
            f"{p} 1 {p} 0 20 0:01.00 /bin/process" for p in range(10, 22)
        ),
    )
    row = h.CpuSampler().sample(now=100)
    assert row["foreign_cpu_pct"] == 240
    assert len(row["top_cpu"]) == 8


def test_quiet_window_restarts_after_unobserved_scheduling_gap():
    h = helper()
    gate = h.QuietGate()
    job = dict(priority=0, quiet=True, env={})
    assert gate.blocked(job, sample(20, 100), 100)
    assert gate.blocked(job, sample(20, 102), 102)
    # A long higher-priority job ran. Two quiet endpoints don't prove that the
    # machine stayed quiet in between; collect a new complete quiet window.
    assert gate.blocked(job, sample(20, 130), 130)
    for now in range(132, 150, 2):
        assert gate.blocked(job, sample(20, now), now)
    assert not gate.blocked(job, sample(20, 150), 150)


def test_stale_contention_file_fails_closed_if_daemon_stops(tmp_path, monkeypatch):
    h = helper()
    path = tmp_path / "flag.json"
    monkeypatch.setenv("GPUQ_CONTENTION_FILE", str(path))
    monkeypatch.setattr(h.time, "time", lambda: 130)
    path.write_text(
        json.dumps(dict(contended=False, events=[], last_sample=dict(time=100)))
    )
    assert h.was_contended(120, 130)
    path.write_text(
        json.dumps(dict(contended=False, events=[], last_sample=dict(time=128)))
    )
    assert not h.was_contended(120, 130)


def test_gate_shell_uses_final_attempt_status_not_pass_in_earlier_attempt(tmp_path):
    import subprocess

    source = (REPO / "scripts/release/gate.sh").read_text()
    start = source.index("      sps=$(")
    end = source.index("      esac", start) + len("      esac")
    body = source[start:end]
    assert "--retry-contended" in source
    for status in ("PASS", "FAIL", "CONTENDED"):
        summary = dict(
            status=status,
            contended=status == "CONTENDED",
            attempts=[dict(status="PASS", contended=True)],
        )
        proc = subprocess.run(
            ["zsh", "-c", 'rec(){ print -r -- "$*"; };\n' + body],
            env={
                **os.environ,
                "PY": sys.executable,
                "sp": json.dumps(summary),
                "spd": "ratio",
            },
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout.strip().startswith("serve-27b.server_path " + status + " ")


def test_adoption_marks_a_gap_even_when_old_cpu_samples_exist(q, monkeypatch):
    h = helper()
    jid = "old-monitor"
    path = q.paths.jobs / (jid + ".json")
    job = dict(
        id=jid,
        pid=123,
        state="running",
        priority=0,
        quiet=True,
        started=90,
        cpu_samples=[sample(20, 100)],
    )
    q._write(path, job)
    (q.paths.logs / (jid + ".rc")).write_text("0")
    (q.paths.logs / (jid + ".contention.json")).write_text(
        json.dumps(dict(contended=False, events=[], last_sample=sample(20, 100)))
    )
    monkeypatch.setattr(q, "job_alive", lambda _: False)
    monkeypatch.setattr(q.clock, "now", lambda: 130)
    monkeypatch.setattr(h.CpuSampler, "sample", lambda *a, **kw: sample(20, 130))
    q._adopt(job, path)
    assert job["contended"]
    assert "unmonitored_before_adoption" in job["contention_reasons"]


@pytest.mark.parametrize("payload", ["null", "[]", '{"last_sample": null}'])
def test_structurally_invalid_flag_fails_closed(tmp_path, payload):
    h = helper()
    path = tmp_path / "invalid.json"
    path.write_text(payload)
    assert h.was_contended(0, 1, path=str(path))


@pytest.mark.parametrize("payload", ["null", "[]", '{"last_sample": null}'])
def test_adoption_survives_structurally_invalid_flag(q, monkeypatch, payload):
    h = helper()
    jid = "invalid-flag"
    path = q.paths.jobs / (jid + ".json")
    job = dict(
        id=jid,
        state="running",
        pid=123,
        priority=0,
        quiet=True,
        started=90,
        cpu_samples=[sample(20, 100)],
    )
    q._write(path, job)
    (q.paths.logs / (jid + ".rc")).write_text("0")
    (q.paths.logs / (jid + ".contention.json")).write_text(payload)
    monkeypatch.setattr(q, "job_alive", lambda _: False)
    monkeypatch.setattr(h.CpuSampler, "sample", lambda *a, **kw: sample(20, 130))
    q._adopt(job, path)
    assert job["contended"] and job["state"] == "done"


def test_only_timing_jobs_wait_for_a_quiet_cpu():
    from gpuq_contention import requires_quiet

    # A correctness / smoke job at any priority starts at once; contention is
    # still recorded for it, it just doesn't block admission.
    assert not requires_quiet(dict(priority=1))
    assert not requires_quiet(dict(priority=0))
    assert requires_quiet(dict(priority=0, quiet=True))
    assert requires_quiet(dict(priority=-1, quiet=True))


@pytest.mark.serial
@pytest.mark.parametrize(
    "cpu,window,max_wait,cap,expected,timeout",
    [
        (20, 4, 60, 300, 4, False),
        (500, 20, 6, 300, 6, True),
        (500, 20, 1800, 8, 8, True),
        (None, 20, 1800, 8, 8, True),
        (500, 20, 1800, 300, 300, True),
    ],
)
def test_daemon_reserves_quiet_winner_instead_of_starting_nonquiet_work(
    q, monkeypatch, cpu, window, max_wait, cap, expected, timeout
):
    ticks = [100.0]
    # this test is about the timeout itself; deferral has its own test
    monkeypatch.setattr(q.gpuq_policy, "MAX_QUIET_DEFERRALS", 0)
    monkeypatch.setattr(q.clock, "now", lambda: ticks[0])
    monkeypatch.setattr(q.time, "time", lambda: ticks[0])
    monkeypatch.setenv("GPUQ_QUIET_HOLD_MAX_S", str(cap))
    quiet = q.submit(
        ["true"],
        "quiet-winner",
        1,
        0,
        quiet=True,
        cpu_config=dict(window_s=window, max_wait_s=max_wait),
    )
    ticks[0] += 1
    regular = q.submit(["true"], "regular", 1, 0)
    ticks[0] = 100
    monkeypatch.setattr(
        helper().QuietGate, "sample", lambda self, now: sample(cpu, now)
    )
    monkeypatch.setattr(
        q.time, "sleep", lambda seconds: ticks.__setitem__(0, ticks[0] + seconds)
    )

    class Finished(BaseException):
        pass

    def execute(job, path, gate):
        assert job["id"] == quiet
        assert ticks[0] == 100 + expected
        assert job.get("quiet_timeout", False) is timeout
        assert q._read(q.paths.jobs / (regular + ".json"))["state"] == "pending"
        # Even a timeout at an instantaneously quiet start must remain contended.
        monkeypatch.setattr(
            helper().CpuSampler, "sample", lambda *a, **kw: sample(20, ticks[0])
        )
        q._run_one(job, path, gate)
        assert job["contended"] is timeout
        raise Finished

    monkeypatch.setattr(q, "_execute", execute)
    with pytest.raises(Finished):
        q.daemon()


@pytest.mark.parametrize("regular_priority", [0, 1, 3])
def test_quiet_timeout_defers_a_timing_job_behind_the_next_job_at_most_three_times(
    q, monkeypatch, regular_priority
):
    """A timing job whose quiet wait timed out used to start under interference (371 GPU-min in 7 days, all discarded)."""
    ticks = [100.0]
    monkeypatch.setattr(q.clock, "now", lambda: ticks[0])
    monkeypatch.setattr(q.time, "time", lambda: ticks[0])
    monkeypatch.setenv("GPUQ_QUIET_HOLD_MAX_S", "10")
    quiet = q.submit(
        ["true"],
        "quiet-winner",
        3,
        0,
        quiet=True,
        cpu_config=dict(window_s=20, max_wait_s=10),
    )
    ticks[0] += 1
    regular = q.submit(["true"], "regular", regular_priority or 1, 0)
    ticks[0] = 100
    busy = dict(pid=7, cpu_pct=80.0, cmd="python -c something")
    monkeypatch.setattr(
        helper().QuietGate,
        "sample",
        lambda self, now: {**sample(500, now), "foreign_models": [busy]},
    )
    monkeypatch.setattr(
        q.time, "sleep", lambda seconds: ticks.__setitem__(0, ticks[0] + seconds)
    )
    order = []

    class Finished(BaseException):
        pass

    def execute(job, path, gate):
        order.append(job["id"])
        if job["id"] == quiet:
            job["done_marker"] = True
            raise Finished
        # the regular job finishes; the next one may be deferred again
        q._patch_job(path, state="done", rc=0, ended=ticks[0])

    monkeypatch.setattr(q, "_execute", execute)
    with pytest.raises(Finished):
        q.daemon()
    assert order[0] == regular  # the timing job stepped aside once
    rec = q._read(q.paths.jobs / f"{quiet}.json")
    assert (
        rec["quiet_deferrals"] == 1
        and "python -c something" in rec["quiet_defer_reason"]
    )


def test_a_timing_job_with_nothing_else_pending_starts_flagged_and_status_names_the_process(
    q, monkeypatch, capsys
):
    pol = q.gpuq_policy
    now = 500.0
    job = dict(
        id="a",
        label="t",
        state="pending",
        priority=1,
        quiet=True,
        quiet_timeout=True,
        quiet_hold_reason="busy",
    )
    assert pol._defer_for_quiet(job, [job], {"a": None}, now) is None
    other = dict(id="b", label="o", state="pending", priority=0, submitted=1)
    job["quiet_deferrals"] = pol.MAX_QUIET_DEFERRALS
    # bounded: then it starts
    assert pol._defer_for_quiet(job, [job, other], {"a": None, "b": None}, now) is None


def test_reserved_quiet_deadline_survives_poll_gap():
    gate = helper().QuietGate()
    job = dict(quiet=True, env={}, quiet_hold_started=100, quiet_hold_limit_s=8)
    assert gate.blocked(job, sample(500, 100), 100)
    assert not gate.blocked(job, sample(500, 110), 110)
    assert job["quiet_timeout"] is True


def test_cpu_sampler_excludes_nice_ten_and_background_builds(monkeypatch):
    outputs = iter(
        [
            "20 1 20 9 25 0:01.00 /bin/foreground\n"
            "21 1 21 10 300 0:01.00 /bin/build\n"
            "22 1 22 15 400 0:01.00 /bin/pytest\n",
            "20 1 20 9 25 0:03.00 /bin/foreground\n"
            "21 1 21 10 300 0:07.00 /bin/build\n"
            "22 1 22 15 400 0:09.00 /bin/pytest\n",
        ]
    )
    monkeypatch.setattr(helper(), "process_snapshot", lambda: next(outputs))
    sampler = helper().CpuSampler()
    assert sampler.sample(now=100)["foreign_cpu_pct"] == 25
    row = sampler.sample(now=102)
    assert row["foreign_cpu_pct"] == 100
    assert [p["pid"] for p in row["top_cpu"]] == [20]


def test_status_reports_quiet_hold_duration_limit_and_reason(q, monkeypatch, capsys):
    jid = q.submit(["true"], "held", 1, 0, quiet=True)
    q._patch_job(
        q.paths.jobs / (jid + ".json"),
        waiting="cpu",
        quiet_hold_started=100,
        quiet_hold_limit_s=300,
        quiet_hold_reason="foreign CPU 500.0% >= 150.0%",
    )
    monkeypatch.setattr(q.clock, "now", lambda: 142)
    monkeypatch.setattr(q, "_daemon_running", lambda: True)
    q.status()
    text = capsys.readouterr().out
    assert "held=42/300s" in text
    assert "foreign CPU 500.0% >= 150.0%" in text


def test_status_names_the_process_a_timing_job_was_deferred_for(q, monkeypatch, capsys):
    jid = q.submit(["true"], "held", 1, 0, quiet=True)
    q._patch_job(
        q.paths.jobs / (jid + ".json"),
        waiting="cpu",
        quiet_deferrals=2,
        quiet_defer_reason="foreign model process 7 busy 80.0% (python -c x)",
    )
    monkeypatch.setattr(q.clock, "now", lambda: 142)
    monkeypatch.setattr(q, "_daemon_running", lambda: True)
    q.status()
    assert (
        "deferred 2x for: foreign model process 7 busy 80.0% (python -c x)"
        in capsys.readouterr().out
    )


def test_priority_pause_reserves_quiet_winner(q, monkeypatch):
    ticks = [100.0]
    monkeypatch.setattr(q.clock, "now", lambda: ticks[0])
    monkeypatch.setattr(q.time, "time", lambda: ticks[0])
    monkeypatch.setattr(q.gpuq_policy, "free_memory_gb", lambda: 100)
    monkeypatch.setattr(q.os, "killpg", lambda *a: None)
    low = q.submit(["true"], "low", 1, -1)
    lp = q.paths.jobs / (low + ".json")
    q._patch_job(lp, state="running", pid=4242, started=90)
    monkeypatch.setattr(q.gpuq_process, "job_owned", lambda job: True)
    quiet = q.submit(["true"], "quiet", 1, 0, quiet=True, cpu_config=dict(max_wait_s=6))
    q.submit(["true"], "regular", 1, 0)
    gate = q.ServingGate()
    gate.cpu = helper().QuietGate()
    monkeypatch.setattr(gate.cpu, "sample", lambda now: sample(500, now))
    executed = []
    monkeypatch.setattr(q, "_execute", lambda job, *a: executed.append(job))
    pauser = q.Pauser(q._read(lp), lp)
    for now in (100, 102, 104):
        ticks[0] = now
        assert q._priority_step(pauser, gate, now)
        assert pauser.paused and not executed
    ticks[0] = 106
    assert q._priority_step(pauser, gate, 106)
    assert [j["id"] for j in executed] == [quiet]
    assert executed[0]["quiet_timeout"]


def test_quiet_reservation_follows_owner_fairness_and_releases_for_higher_priority(
    q, monkeypatch
):
    ticks = [100.0]
    monkeypatch.setattr(q.clock, "now", lambda: ticks[0])
    monkeypatch.setattr(q.time, "time", lambda: ticks[0])
    quiet = q.submit(["true"], "quiet", 1, 0, quiet=True)
    regular = q.submit(["true"], "regular", 1, 0)
    q._patch_job(
        q.paths.jobs / (quiet + ".json"), cwd="/tmp", env=dict(GPUQ_OWNER="quiet-owner")
    )
    q._patch_job(
        q.paths.jobs / (regular + ".json"),
        cwd="/tmp",
        env=dict(GPUQ_OWNER="recent-owner"),
        submitted=99,
    )
    q._write(
        q.paths.jobs / "history.json",
        dict(
            id="history",
            state="done",
            submitted=1,
            started=98,
            cwd="/tmp",
            env=dict(GPUQ_OWNER="recent-owner"),
        ),
    )
    gate = q.ServingGate()
    gate.cpu = helper().QuietGate()
    monkeypatch.setattr(gate.cpu, "sample", lambda now: sample(500, now))
    assert q._admit(q._jobs(), gate) is None
    path = q.paths.jobs / (quiet + ".json")
    assert q._read(path)["quiet_hold_started"] == 100
    ticks[0] = 102
    urgent = q.submit(["true"], "urgent", 1, 1)
    assert q._admit(q._jobs(), gate)["id"] == urgent
    held = q._read(path)
    assert held["quiet_hold_started"] is None
    assert held["quiet_hold_elapsed_s"] == 2
    assert held["waiting"] == "slot"


def test_default_threshold_scales_with_cores(monkeypatch):
    import importlib

    h = helper()
    monkeypatch.setattr(h.os, "cpu_count", lambda: 18)
    monkeypatch.delenv("GPUQ_CPU_THRESHOLD", raising=False)
    fresh = importlib.reload(h)
    try:
        assert fresh.DEFAULTS["threshold_pct"] == 1620.0
    finally:
        monkeypatch.undo()
        importlib.reload(fresh)


# ---- foreign model processes (servers started outside gpuq) ----


def _fake_ps(monkeypatch, h, snaps, args):
    it = iter(snaps)
    monkeypatch.setattr(h, "process_snapshot", lambda: next(it))
    monkeypatch.setattr(h, "process_args", lambda: args)
    monkeypatch.setattr(h.os, "getloadavg", lambda: (1, 1, 1))


SERVE = "python -m yunshu_cli serve --port 8000 --models-dir /tmp/m"
ARGS = {
    10: "python /app/bench.py",
    30: SERVE,
    31: "uvicorn yunshu_gateway.app:app",
    32: "/usr/bin/vim notes.txt",
    33: "python -m mlx_lm.server --model x",
    34: "python -m yunshu_cli serve --port 1",  # nice 10: excluded
    35: "python gpuq.py run -- python -m yunshu_cli serve",  # gpuq client
}


def _rows(t30, t31=0, t33=0):
    return (
        "10 1 10 0 5 0:01.00 python\n"
        f"30 1 30 0 0 0:{t30:05.2f} python\n31 1 31 0 0 0:{t31:05.2f} python\n"
        "32 1 32 0 0 0:00.00 vim\n"
        f"33 1 33 0 0 0:{t33:05.2f} python\n34 1 34 10 0 0:00.00 python\n"
        "35 1 35 0 0 0:00.00 python\n"
    )


def test_foreign_model_listed_but_idle_does_not_latch(monkeypatch, q):
    h = helper()
    _fake_ps(monkeypatch, h, [_rows(0)] * 3, ARGS)
    job = dict(id="j", pid=10, quiet=True, env={})
    path = q.paths.jobs / "j.json"
    q._write(path, job)
    m = h.ContentionMonitor(job, path, q.paths.logs, q._write, q._read)
    m.record("start", now=100)
    m.record("poll", now=102)
    assert not job.get("contended")
    pids = {x["pid"] for x in job["foreign_model_processes"]}
    assert pids == {30, 31, 33}  # not vim, nice>=10, gpuq client, or the job
    assert all(x["max_cpu_pct"] < 15 for x in job["foreign_model_processes"])


def test_busy_foreign_model_latches_with_reason(monkeypatch, q):
    h = helper()
    _fake_ps(monkeypatch, h, [_rows(0), _rows(1.0)], ARGS)
    job = dict(id="j", pid=10, quiet=True, env={})
    path = q.paths.jobs / "j.json"
    q._write(path, job)
    m = h.ContentionMonitor(job, path, q.paths.logs, q._write, q._read)
    m.record("start", now=100)
    assert not job.get("contended")
    m.record("poll", now=102)  # 1s cpu in 2s = 50%
    assert job["contended"]
    reason = [r for r in job["contention_reasons"] if r.startswith("foreign model")]
    assert reason == [f"foreign model process 30 busy 50.0% ({SERVE})"]
    top = max(job["foreign_model_processes"], key=lambda x: x["max_cpu_pct"])
    assert (top["pid"], top["max_cpu_pct"]) == (30, 50.0)


def test_foreign_model_threshold_env_and_extra_pattern(monkeypatch, q):
    h = helper()
    args = {10: "x", 30: "/opt/mymodel-runner --serve"}
    monkeypatch.setenv("GPUQ_FOREIGN_MODEL_PATTERNS", "mymodel-runner")
    _fake_ps(monkeypatch, h, [_rows(0), _rows(1.0)], args)
    job = dict(
        id="j", pid=10, quiet=True, env=dict(os.environ, GPUQ_FOREIGN_MODEL_CPU="80")
    )
    path = q.paths.jobs / "j.json"
    q._write(path, job)
    m = h.ContentionMonitor(job, path, q.paths.logs, q._write, q._read)
    m.record("start", now=100)
    m.record("poll", now=102)  # 50% < 80%
    assert not job.get("contended")
    assert [x["pid"] for x in job["foreign_model_processes"]] == [30]


def test_busy_foreign_model_blocks_quiet_admission(monkeypatch):
    h = helper()
    _fake_ps(monkeypatch, h, [_rows(0), _rows(1.0), _rows(2.0)], ARGS)
    gate = h.QuietGate()
    job = dict(priority=0, quiet=True, env={})
    gate.blocked(job, gate.sample(100), 100)
    for t in (102, 104):
        assert gate.blocked(job, gate.sample(t), t)  # busy server: never quiet
    assert job["quiet_since"] is None


def test_cli_and_ci_sandbox_commands_are_not_foreign_models():
    """2026-10-09: a 52-min snapshot cell was voided because ci-local's unit tests ran
    `python -m yunshu_cli --json model info` (CPU only) and every yunshu_cli invocation
    matched as a foreign model runtime. Only commands that load a model count."""
    h = helper()
    pats = h.foreign_model_patterns({})

    def hit(cmd):
        return h.is_foreign_model_cmd(cmd, pats)

    assert not hit(
        "/tmp/ycl-2b62cc7e/.venv/bin/python -m yunshu_cli --json model info x"
    )
    assert not hit("/Users/u/Yunshu/.venv/bin/python -m yunshu_cli config")
    assert not hit(
        "/tmp/ycl-abc/.venv/bin/python -m yunshu_cli serve -m tiny"
    )  # CI sandbox
    assert hit("/Users/u/Yunshu/.venv/bin/python -m yunshu_cli serve -m /models/27b")
    assert hit("/opt/homebrew/bin/yunshu serve -m qwen")
    assert hit("python -m mlx_lm.server --model x")
    # a search or listing whose argv mentions a runtime is not one (audit 2026-11-02:
    # 13 of 17 foreign-model hits were an agent's own grep)
    assert not hit("grep -rlE (yunshu_cli\\.doctor|yunshu_cli\\.serve) python")
    assert not hit("/usr/bin/grep -il mtp|mlx_vlm|flash_next scripts")
    assert not hit(f"du -sg {_vpaths.TEST_ENVS}/agentfail/bin/yunshu serve")
    assert hit("uv run yunshu serve -m /models/27b")


def test_large_host_swap_growth_during_job_latches_contended(monkeypatch, q):
    h = helper()
    _fake_ps(monkeypatch, h, [_rows(0)] * 3, ARGS)
    swap = iter([1_000_000_000, 1_010_000_000, 3_000_000_000])
    monkeypatch.setattr(h, "swapout_bytes", lambda: next(swap))
    job = dict(id="j", pid=10, quiet=True, env={})
    path = q.paths.jobs / "j.json"
    q._write(path, job)
    m = h.ContentionMonitor(job, path, q.paths.logs, q._write, q._read)
    m.record("start", now=100)
    m.record("poll", now=102)  # +10 MB: under the 64 MB default
    assert not job.get("contended")
    m.record("poll", now=104)  # +2 GB host swap-in exceeds the 1 GiB backstop
    assert job["contended"] and "swap" in job["contention_reasons"]
    assert job["swap_mb"] == 2000.0
    assert q._read(path)["swap_mb"] == 2000.0


def test_unreadable_swap_fails_closed(monkeypatch, q):
    h = helper()
    _fake_ps(monkeypatch, h, [_rows(0)] * 2, ARGS)
    monkeypatch.setattr(h, "swapout_bytes", lambda: None)
    job = dict(id="j", pid=10, quiet=True, env={})
    path = q.paths.jobs / "j.json"
    q._write(path, job)
    m = h.ContentionMonitor(job, path, q.paths.logs, q._write, q._read)
    m.record("start", now=100)
    assert job["contended"] and "swap_unreadable" in job["contention_reasons"]


def test_swapout_bytes_reads_vm_stat(monkeypatch):
    h = helper()
    out = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nSwapins:   3.\nSwapouts:   9.\n"
    monkeypatch.setattr(
        h.subprocess,
        "run",
        lambda *a, **k: h.subprocess.CompletedProcess(a, 0, out, ""),
    )
    assert h.real_swapout_bytes() == 3 * 16384


def test_a_cpu_heavy_holder_never_holds_a_timing_job_and_its_niced_cpu_is_not_foreign_load(
    q, monkeypatch
):
    """11-29: the first cpu-heavy held timing jobs for a live holder and the M5 sat idle with ten p5 jobs queued. The holder record is attribution only; the
    command runs niced (and at background QoS), which the sampler already ignores."""
    import cpu_heavy

    h = helper()
    jid = q.submit(["true"], "timing", 1, 0, quiet=True, cpu_config=dict(window_s=0))
    path = q.paths.jobs / (jid + ".json")
    gate = q.ServingGate()
    gate.cpu = h.QuietGate()
    monkeypatch.setattr(q.clock, "now", lambda: 100.0)
    monkeypatch.setattr(gate.cpu, "sample", lambda now: sample(20, now))
    monkeypatch.setattr(
        cpu_heavy, "holders", lambda base=None: [{"label": "playwright", "pid": 4242}]
    )
    assert q.gpuq_policy._blocker(q._read(path), gate) is None, (
        "a live holder must not hold the GPU idle"
    )
    rows = "\n".join(
        f"{p} 1 {p} {nice} {pct} 0:10.00 {name}"
        for p, nice, pct, name in ((11, 10, 700.0, "chrome"), (12, 0, 5.0, "bash"))
    )
    monkeypatch.setattr(h, "process_snapshot", lambda: rows)
    s = h.CpuSampler().sample()
    assert s["foreign_cpu_pct"] == 5.0, (
        "a process niced to 10 (the cpu-heavy wrapper) is not foreign load"
    )


_FEED = [0]


def _feed(q, series, admission, peaks=(), step=2.0, bound=450.0, niced=0.0):
    """Run a ContentionMonitor over ``series`` (one poll every ``step`` s) after an admission sample; ``peaks`` are poll indexes forced to a spike."""
    h = helper()
    _FEED[0] += 1
    jid = q.submit(
        ["true"],
        f"feed{_FEED[0]}",
        1,
        0,
        quiet=True,
        cpu_config=dict(threshold_pct=1620.0, measure_pct=bound),
    )
    path = q.paths.jobs / (jid + ".json")
    job = q._read(path)
    job["started"] = 1000.0
    job["cpu_admission_sample"] = sample(admission, 1000.0)
    mon = h.ContentionMonitor(job, path, q.paths.logs, q._write, q._read)
    t = 1000.0
    for i, cpu in enumerate(series):
        t += step
        v = 585 if i in peaks else cpu
        mon.sampler = types.SimpleNamespace(
            owned=set(),
            sample=lambda pid, now=None, v=v, t=t: dict(
                sample(v, t), since=t - step, niced_cpu_pct=niced
            ),
        )
        mon.record("poll", now=t)
    return job


def test_peaks_do_not_make_a_timing_job_contended_but_sustained_load_does(q):
    """fv2-rerun-fixmodm7-glm-5.3 ran three times: each run was flagged by 2 s spikes of 537 / 585 / 627% (0.1-1.5% of a 2000 s window) and its verdict waited.
    A job is contended by sustained foreign load over its window (>= 5% of it above the bound after the pre-start baseline, or a mean excess of 40% of the
    bound); the peak stays a note."""
    fixture = json.loads(
        (
            Path(__file__).parent / "fixtures" / "glm_rerun_cpu_samples_1129.json"
        ).read_text()
    )
    for name, run in fixture.items():
        # the saved periodic samples stand for the window; the 13 / 4 / 1 two-second spikes of the real polls are put back on top of them
        # a 30 s sample covers 15 polls of 2 s
        series = [c for c in run["series"] for _ in range(15)]
        spikes = {
            ".r0": range(100, 126, 2),
            ".r1": range(100, 108, 2),
            ".r2": [100],
        }.get(name, [])
        job = _feed(q, series, run["admission"], peaks=set(spikes))
        assert not job.get("contended"), (
            name,
            job.get("contention_reasons"),
            job.get("foreign_cpu_above_s"),
        )
        assert job["foreign_cpu_max_pct"] >= 585, "the peak is still recorded as a note"
    # 700% for 240 s from the start of the window: sustained
    steady = _feed(q, [700] * 120, 100)
    assert (
        steady["contended"] and "foreign_cpu_sustained" in steady["contention_reasons"]
    )
    # a Playwright suite that starts mid-job and runs for a fifth of it
    late = _feed(q, [100] * 150 + [700] * 40 + [100] * 110, 100)
    assert late["contended"]
    # no single poll at the bound, but a mean excess of 230% (>= 40% of 450) over 400 s
    mean_high = _feed(q, [330] * 200, 100)
    assert mean_high["contended"]
    # a steady process present before the start (the baseline) is not load
    steady_user = _feed(q, [250] * 200, 250)
    assert (
        not steady_user["contended"] and steady_user["foreign_cpu_baseline_pct"] == 225
    )
    assert not _feed(q, [100] * 20, 100).get("contended"), (
        "no decision before a minute of the window has been seen"
    )
    saturated = _feed(q, [1700] * 3, 100)  # the saturation bound still applies at once
    assert saturated["contended"]


def test_a_niced_burner_makes_a_timing_job_contended_and_is_recorded(q, monkeypatch):
    """D9 (W-GENGAP): a cpu-heavy build, niced and at background QoS, swung Qwen3-Omni reps 61-90 tok/s while gpuq said quiet, because the sampler ignored every process
    niced to 10 or more. Admission still ignores it (a holder never delays a timing job), but its CPU is sampled and COUNTS in the measurement of a timing job."""
    h = helper()
    rows = "\n".join(
        f"{p} 1 {p} {nice} {pct} 0:10.00 {name}"
        for p, nice, pct, name in (
            (11, 10, 700.0, "clang"),
            (12, 15, 200.0, "node"),
            (13, 0, 5.0, "bash"),
        )
    )
    monkeypatch.setattr(h, "process_snapshot", lambda: rows)
    s = h.CpuSampler().sample()
    assert s["foreign_cpu_pct"] == 5.0 and s["niced_cpu_pct"] == 900.0
    assert [p["name"] for p in s["top_niced"]] == ["clang", "node"]
    # 4 minutes beside a 7-core niced burner: the foreign load alone is the 100% baseline
    burner = _feed(q, [100] * 120, 100, niced=700.0)
    assert (
        burner["contended"]
        and "foreign_cpu_sustained" in burner["contention_reasons"]
        and "niced_cpu_present" in burner["contention_reasons"]
    )
    assert (
        burner["niced_cpu_max_pct"] == 700.0 and burner["niced_cpu_mean_pct"] == 700.0
    )
    quiet = _feed(q, [100] * 120, 100)  # the same window without it
    assert not quiet.get("contended") and quiet["niced_cpu_max_pct"] == 0.0
    # a status line's worth of niced work is recorded, not contention
    light = _feed(q, [100] * 120, 100, niced=40.0)
    assert not light.get("contended") and light["niced_cpu_max_pct"] == 40.0


def _noise_snap(procs):
    """ps rows for the sampler: procs maps pid -> (command name, cumulative CPU seconds)."""
    return "".join(
        f"{pid} 1 {pid} 0 0 {int(sec // 60)}:{sec % 60:05.2f} {name}\n"
        for pid, (name, sec) in procs.items()
    )


# The measure bound is 25% of the cores (gpuq_contention._MEASURE_THRESHOLD). These tests' load figures (97% x 3 processes, 250% steady)
# were written for an 18-core host: pinned, they judge the same on a 3-core hosted runner, where the real bound is 75%.
MEASURE_18_CORES = 25.0 * 18


def _noise_run(q, monkeypatch, series, job, start=100.0):
    """Drive a monitor one tick per second. series: list of {pid: (name, cumulative CPU s)}; pid 10 is the job."""
    h = helper()
    snaps = [_noise_snap({10: ("python", 0.0), **tick}) for tick in series]
    _fake_ps(monkeypatch, h, snaps, {})
    path = q.paths.jobs / (job["id"] + ".json")
    q._write(path, job)
    m = h.ContentionMonitor(job, path, q.paths.logs, q._write, q._read)
    for k in range(len(series)):
        m.record("poll", now=start + k)
    return m


def _cum(pct, n):
    """Cumulative CPU seconds of a process running at pct percent of one core for n one-second ticks."""
    return [round(pct / 100 * (k + 1), 3) for k in range(n)]


def test_sampler_window_average_needs_a_full_window(monkeypatch, q):
    h = helper()
    snaps = [_noise_snap({10: ("python", 0.0), 40: ("bfs", s)}) for s in _cum(150, 12)]
    _fake_ps(monkeypatch, h, snaps, {})
    sampler = h.CpuSampler(window_s=10.0)
    rows = [sampler.sample(pid=10, now=100.0 + k) for k in range(12)]
    assert all(
        not r["proc_avg"] for r in rows[:10]
    )  # the first full window closes at +10 s
    assert rows[10]["proc_avg"][0]["name"] == "bfs"
    assert rows[10]["proc_avg"][0]["avg_pct"] == pytest.approx(150, abs=1)
    assert rows[11]["by_name"] == {"bfs": 150.0}


def test_one_spike_is_not_a_sustained_process(q, monkeypatch):
    # 10 quiet ticks, one 300% tick, then quiet: the 10 s window averages 30%, below proc_pct
    series = [{40: ("bfs", 0.0 if k < 10 else 3.0)} for k in range(25)]
    job = dict(
        id="spike",
        pid=10,
        quiet=True,
        env={},
        started=100.0,
        contention_config={"threshold_pct": 1000},
    )
    m = _noise_run(q, monkeypatch, series, job)
    assert not job.get("contended"), job.get("contention_reasons")
    assert m.job["cpu_summary"]["offenders"][0]["name"] == "bfs"


def test_sustained_foreign_process_latches_and_names_it(q, monkeypatch):
    series = [{40: ("bfs", s)} for s in _cum(150, 25)]
    job = dict(
        id="proc",
        pid=10,
        quiet=True,
        env={},
        started=100.0,
        contention_config={"threshold_pct": 1000},
    )
    m = _noise_run(q, monkeypatch, series, job)
    assert job["contended"]
    assert any(
        r.startswith("foreign_process_sustained bfs pid 40")
        for r in job["contention_reasons"]
    )
    assert job["cpu_summary"]["offenders"][0]["name"] == "bfs"
    assert job["cpu_summary"]["ticks"] == 25
    lines = (q.paths.logs / "proc.cpu.jsonl").read_text().splitlines()
    assert (
        len(lines) == 25 and '"bfs"' in lines[-1]
    )  # every tick is traced, not 30 s samples
    assert len(job["cpu_samples"]) == 1  # the periodic list keeps its sample_s cadence
    # the verify tool reads the latched flag as a contended timing job (INCONCLUSIVE timing)
    from yunshu_verify.gpuq import Job
    from yunshu_verify.queue import judge_timing

    assert Job(job).contended is True
    assert judge_timing({"cell": "PASS"}, {"cell"}, Job(job).contended) == {
        "cell": "INCONCLUSIVE"
    }
    assert "foreign CPU" in m.summary() and "bfs" in m.summary()


def test_run_mean_over_150_latches_without_any_single_process(q, monkeypatch):
    # three processes at 97% each: the run mean is 291% (a 290% foreign run) and no process passes 100%
    series = [{41: ("a", s), 42: ("b", s), 43: ("c", s)} for s in _cum(97, 70)]
    job = dict(
        id="mean",
        pid=10,
        quiet=True,
        env={},
        started=100.0,
        contention_config={"threshold_pct": 1000, "measure_pct": MEASURE_18_CORES},
    )
    _noise_run(q, monkeypatch, series, job)
    assert job["contended"]
    assert [r.split()[0] for r in job["contention_reasons"]] == [
        "foreign_cpu_sustained"
    ]
    # the first tick has no CPU history (0%), so the mean over 70 ticks is 291 * 69 / 70
    assert job["cpu_summary"]["mean_foreign_pct"] == pytest.approx(291 * 69 / 70, abs=1)


def test_quiet_run_and_non_timing_job_do_not_latch(q, monkeypatch):
    quiet = [{40: ("bfs", s)} for s in _cum(20, 30)]
    job = dict(id="quiet", pid=10, quiet=True, env={}, started=100.0)
    _noise_run(q, monkeypatch, quiet, job)
    assert not job.get("contended")
    busy = [{40: ("bfs", s)} for s in _cum(150, 25)]
    plain = dict(
        id="plain",
        pid=10,
        quiet=False,
        env={},
        started=100.0,
        contention_config={"threshold_pct": 1000},
    )
    _noise_run(q, monkeypatch, busy, plain)
    assert not plain.get(
        "contended"
    )  # the sustained rules are for timing (--quiet) jobs only


def test_steady_pre_start_load_is_baseline_not_run_mean_load(q, monkeypatch):
    # 250% in three steady processes from before the start (admission saw it): each stays under
    # proc_pct, and the run-mean rule judges the excess over the 225% cap (25%), not the raw 250%
    series = [{41: ("u1", s), 42: ("u2", s), 43: ("u3", s)} for s in _cum(83.3, 70)]
    job = dict(
        id="steady",
        pid=10,
        quiet=True,
        env={},
        started=100.0,
        contention_config={"threshold_pct": 1000, "measure_pct": MEASURE_18_CORES},
    )
    job["cpu_admission_sample"] = dict(foreign_cpu_pct=250.0, time=100.0)
    _noise_run(q, monkeypatch, series, job)
    assert not job.get("contended"), job.get("contention_reasons")
    # the baseline is capped at half the measure bound
    assert job["foreign_cpu_baseline_pct"] == min(250.0, MEASURE_18_CORES / 2)


def test_the_serving_gate_engine_is_not_a_busy_foreign_model(q, monkeypatch):
    # production's idle Qwen4 engine sat at ~15.7% CPU (SSD cache writes, console polls) with no request in
    # flight and marked every quality capture contended; the serving gate already gates on its activity
    gc = helper()
    monkeypatch.setenv("GPUQ_SERVING_URLS", "http://127.0.0.1:8000")
    ports = gc.serving_ports()
    assert ports == {8000}
    prod = "python -m yunshu_cli " + "serve --host 0.0.0.0 --port 8000 --models-dir /m"
    other = "python -m yunshu_cli " + "serve --port 18990"
    assert gc.is_serving_cmd(prod, ports) and not gc.is_serving_cmd(other, ports)
    cfg = gc.contention_config()
    sample = dict(
        foreign_models=[
            dict(pid=1, cmd=prod, cpu_pct=40.0, serving=True),
            dict(pid=2, cmd=other, cpu_pct=40.0, serving=False),
        ]
    )
    assert [m["pid"] for m in gc.busy_foreign_models(sample, cfg)] == [2]
