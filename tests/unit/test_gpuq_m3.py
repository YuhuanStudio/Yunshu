"""Second-lane transport contracts without contacting the user's laptop."""

import contextlib
import importlib
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from yunshu_verify import paths as _vpaths

DEV = Path(__file__).resolve().parents[2] / "scripts/dev"
sys.path.insert(0, str(DEV))
sys.path.insert(0, str(DEV.parent / "research"))


def _isolated_env(tmp_path):
    """Test env without the outer gpuq job's tag: the worker kills every process carrying
    GPUQ_JOB_ID, so an inherited tag would SIGKILL the pytest run itself (2026-11-11)."""
    import os

    return {k: v for k, v in os.environ.items() if k != "GPUQ_JOB_ID"} | {
        "TMPDIR": str(tmp_path)
    }


def _scrub_inherited_env(monkeypatch):
    """submit() scans the whole environment for absolute paths, so an inherited value that names
    another checkout reads as this job's source. Three kinds come from outside the test: a yv verify
    tree (yv runs this file inside one), an m3run worktree (m3run exports run() with its worktree
    path in BASH_FUNC_run%%, so every helper-run test saw a second checkout, 2026-11-20), and a
    PYTHONPATH into either. Each test names its own checkouts, so these are removed."""
    for key, value in list(os.environ.items()):
        if (
            key.startswith("BASH_FUNC_")
            or "/verify/trees/" in value
            or "/.m3-wt/" in value
        ):
            monkeypatch.delenv(key)
    monkeypatch.delenv("PYTHONPATH", raising=False)


@pytest.fixture
def queue(tmp_path, monkeypatch):
    import gpuq

    _scrub_inherited_env(monkeypatch)
    monkeypatch.setenv("GPUQ_DIR", str(tmp_path))
    q = importlib.reload(gpuq)
    q.paths.jobs.mkdir()
    q.paths.logs.mkdir()
    monkeypatch.setattr(q, "_ensure_daemon", lambda: None)
    return q


def test_device_admission(queue):
    with pytest.raises(ValueError, match="quiet"):
        queue.submit(["true"], "quiet", 1, 0, quiet=True, device="any")
    with pytest.raises(ValueError, match="28 GB"):
        queue.submit(["true"], "big", 1, 0, mem_gb=29, device="m3")
    for device in ("m3", "any", "m5"):
        jid = queue.submit(["true"], device, 1, 0, mem_gb=16, device=device)
        row = queue._read(queue.paths.jobs / (jid + ".json"))
        assert row["device"] == device
        assert row["pid"] is None and row["rc"] is None
    jid = queue.submit(["true"], "default", 1, 0)
    assert queue._read(queue.paths.jobs / (jid + ".json"))["device"] == "m5"


def test_mapping(monkeypatch):
    from gpuq_remote import mapped, paths

    monkeypatch.setattr("subprocess.check_output", lambda *a, **k: "/src/wt\n")
    job = dict(
        id="smoke",
        cwd="/src/wt/sub",
        cmd=[
            "/src/.venv/bin/python",
            f"--model={_vpaths.MODELS_SECONDARY}/Q27/a",
            f"{_vpaths.BUILD_ROOT}/one.json",
        ],
        env={"MODEL": f"{_vpaths.MODELS_PRIMARY}/Q08", "SRC": "/src/wt"},
    )
    top, wt, pairs, models = paths(job, "/remote")
    assert top == "/src/wt"
    assert mapped(job["cwd"], pairs) == wt + "/sub"
    assert mapped(job["cmd"][0], pairs) == "/remote/.venv/bin/python"
    assert mapped(job["cmd"][1], pairs) == "--model=/remote/.m3-home/models/Q27/a"
    assert mapped(job["cmd"][2], pairs) == "/remote/.m3-home/out/one.json"
    assert len(models) == 2


def test_catalogue_models_mapped_not_synced(monkeypatch):
    """local.env's checkpoint catalogue rides in every job's env; syncing it all
    stalled every M3 job (2026-10-06). Only named checkpoints are synced."""
    import gpuq_remote
    from gpuq_remote import mapped, paths

    monkeypatch.setattr("subprocess.check_output", lambda *a, **k: "/src/wt\n")
    monkeypatch.setattr(gpuq_remote, "_catalogue_keys", lambda: {"M", "M_OMNI"})
    job = dict(
        id="smoke",
        cwd="/src/wt",
        cmd=["python", "--model", f"{_vpaths.MODELS_PRIMARY}/Q08"],
        env={
            "M": f"{_vpaths.MODELS_PRIMARY}/Q27",
            "M_OMNI": f"{_vpaths.MODELS_PRIMARY}/Omni30",
            "YUNSHU_DRAFT": f"{_vpaths.MODELS_PRIMARY}/Draft",
            # the scripts/dev wrappers export paths.py --sh: a catalogue too (agentcompat m3 refused on it)
            "YVP_FLAGSHIP_MODEL": f"{_vpaths.MODELS_PRIMARY}/Q27",
        },
    )
    _, _, pairs, models = paths(job, "/remote")
    assert sorted(Path(m).name for m in models) == ["Draft", "Q08"]
    assert mapped(job["env"]["M"], pairs) == "/remote/.m3-home/models/Q27"
    job["env"]["GPUQ_M3_SYNC"] = "M"
    _, _, _, models = paths(job, "/remote")
    assert sorted(Path(m).name for m in models) == ["Draft", "Q08", "Q27"]


def test_lanes_concurrent_any_once(queue, monkeypatch):
    events = []
    barrier = threading.Barrier(2)

    def execute(job, path, gate):
        events.append((job["id"], job["device"]))
        barrier.wait(timeout=5)
        job.update(state="done", rc=0, ended=time.time())
        queue._write(path, job)

    monkeypatch.setenv("GPUQ_M3_IDLE_S", "0")  # no question to the real laptop
    monkeypatch.setattr(queue, "_execute", execute)
    monkeypatch.setattr(queue, "POLL_S", 0.01)
    monkeypatch.setattr(queue, "IDLE_EXIT_S", 0.03)
    queue.submit(["true"], "m5", 1, 0)
    queue.submit(["true"], "any", 1, 0, device="any")
    queue.daemon()
    assert len(events) == 2
    assert {device for _, device in events} == {"m3", "m5"}
    assert len({jid for jid, _ in events}) == 2


@pytest.mark.parametrize("reason", ["cancelled", "timeout", "stalled"])
def test_transport_interrupt_kills_owned_process(queue, monkeypatch, reason):
    import gpuq_remote
    from gpuq_remote import InterruptedError, Remote

    # the local hard bound is timeout_s + the lock queue
    monkeypatch.setattr(gpuq_remote, "LOCK_WAIT_S", 0)
    job = dict(
        id="interrupt",
        env={},
        timeout_s=0.02 if reason == "timeout" else 60,
        stall_s=0.02 if reason == "stalled" else 60,
        state="running",
    )
    path = queue.paths.jobs / "interrupt.json"
    queue._write(path, {**job, "cancel": reason == "cancelled"})
    # Persisted cancel is merged in production by the CLI after launch.
    original = queue._write

    def write(p, data):
        original(p, {**data, "cancel": reason == "cancelled"})

    monkeypatch.setattr(queue, "_write", write)
    with (queue.paths.logs / "interrupt.log").open("w") as log:
        remote = Remote(job, path, queue, log)
        with pytest.raises(InterruptedError, match=reason):
            remote.call([sys.executable, "-c", "import time; time.sleep(30)"])
    assert not queue._alive(job["pid"])


@pytest.mark.parametrize("rc,broken", [(0, False), (7, False), (None, True)])
def test_remote_receipt_and_rsync_on_failure(queue, monkeypatch, tmp_path, rc, broken):
    from gpuq_remote import Remote

    calls, copies = [], []
    source = str(tmp_path / "result.json")
    job = dict(
        id="fake",
        cwd=str(tmp_path),
        env={},
        cmd=["python", "--out", source],
        timeout_s=60,
        stall_s=60,
        state="running",
        rc=None,
    )

    def check(cmd, **kwargs):
        if "rev-parse" in cmd:
            return str(tmp_path) + "\n"
        if "write-tree" in cmd or "commit-tree" in cmd:
            return "abc\n"
        if "df -k" in " ".join(cmd):
            return str(500 * 2**20) + "\n"  # 500 GiB free, no checkpoints to send
        return str(rc)

    monkeypatch.setattr("subprocess.check_output", check)

    def call(self, cmd, env=None):
        calls.append(cmd)
        if broken and "remote lock timeout" in " ".join(cmd):
            raise RuntimeError("ssh failed")

    def sync(self, src, dest, back=False):
        copies.append((src, dest, back))
        if back:
            Path(dest).write_text('{"complete": true}\n')

    monkeypatch.setattr(Remote, "call", call)
    monkeypatch.setattr(Remote, "sync", sync)
    monkeypatch.setattr(Remote, "stop", lambda self: calls.append("stop"))
    path = queue.paths.jobs / "fake.json"
    queue._write(path, job)
    with (queue.paths.logs / "fake.log").open("w") as log:
        remote = Remote(job, path, queue, log)
        if broken:
            with pytest.raises(RuntimeError, match="ssh failed"):
                remote.run()
        else:
            remote.run()
            assert job["rc"] == rc
    assert calls[-1] == "stop"
    assert copies[-1][2] is True
    import json

    assert json.loads(Path(source).read_text())["device"] == "m3"


def test_analysis_guardrails():
    from device_evidence import require_same_device

    with pytest.raises(ValueError, match="mixed-device"):
        require_same_device([{"device": "m3"}], [{"device": "m5"}])
    with pytest.raises(ValueError, match="performance verdict refused"):
        require_same_device([{"arms": [{"device": "m3"}]}], performance=True)
    assert require_same_device([{"device": "m3"}], [{"device": "m3"}]) == "m3"
    from decision_table import verdict

    assert "performance verdict refused" in verdict(
        [{"device": "m3", "complete": True}], None
    )
    from analyze_dflash_shape import summarize

    with pytest.raises(ValueError, match="performance verdict refused"):
        summarize([], {"device": "m3"})


def test_claim_any_is_exclusive(queue):
    jid = queue.submit(["true"], "any", 1, 0, device="any")
    path = queue.paths.jobs / (jid + ".json")
    first, second = queue._read(path), queue._read(path)
    assert queue._claim(first, "m3")
    assert not queue._claim(second, "m5")
    assert queue._read(path)["device"] == "m3"


def test_m3_smoke_cannot_approve_m5_receipt():
    from audit_flag_matrix import validate_smoke
    from audit_legacy_replay import eligible_smoke

    with pytest.raises(ValueError, match="performance verdict refused"):
        validate_smoke({"device": "m3"}, "sha", [])
    with pytest.raises(ValueError, match="mixed-device"):
        eligible_smoke({"device": "m5"}, {"device": "m3"}, "sha")


def test_mapping_respects_path_boundary():
    from gpuq_remote import mapped

    assert (
        mapped("/src/wt-other/file", [("/src/wt", "/remote/wt")])
        == "/src/wt-other/file"
    )
    assert (
        mapped("--out=/src/wt/file", [("/src/wt", "/remote/wt")])
        == "--out=/remote/wt/file"
    )


def test_remote_stop_only_signals_job_group(queue, monkeypatch):
    from gpuq_remote import Remote

    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return type("Result", (), {"returncode": 0})()

    monkeypatch.setattr("subprocess.run", run)
    job = dict(id="owned", env={}, timeout_s=30)
    with (queue.paths.logs / "owned.log").open("w") as log:
        Remote(job, queue.paths.jobs / "owned.json", queue, log).stop()
    script = calls[0][-1]
    assert "owned.pid" in script
    assert "kill -TERM --" in script and "kill -KILL --" in script
    assert "daemon" not in script


def test_quarantine_blocks_only_m3_lane(queue, monkeypatch):
    queue._write(queue.paths.root / "m3-quarantine.json", {"error": "ssh down"})
    remote = queue.submit(["true"], "remote", 1, 0, device="m3")
    local = queue.submit(["true"], "local", 1, 0)

    class StopError(Exception):
        pass

    def execute(job, path, gate):
        assert job["id"] == local
        raise StopError

    monkeypatch.setattr(queue, "_execute", execute)
    with pytest.raises(StopError):
        queue.daemon()
    assert queue._read(queue.paths.jobs / (remote + ".json"))["state"] == "pending"


def test_collection_never_promotes_m3_source_evidence(tmp_path):
    import json

    from device_evidence import require_same_device, stamp_output

    path = tmp_path / "analysis.json"
    path.write_text('{"arms": [{"device": "m3", "tps": 1}]}')
    stamp_output(path, "m5")
    rows = json.loads(path.read_text())
    assert rows["execution_device"] == "m5"
    assert rows["arms"][0]["device"] == "m3"
    with pytest.raises(ValueError, match="mixed-device"):
        require_same_device([rows], performance=True)


def test_stamp_never_writes_through_a_symlink(tmp_path):
    """A model variant dir symlinks its base checkpoint's files; an --out on the variant must not stamp the base
    (12-14: the PLE variant build wrote 207 stamp keys into the production checkpoint's config.json)."""
    from device_evidence import stamp_output

    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text('{"model_type": "qwen4_exp"}')
    variant = tmp_path / "variant"
    variant.mkdir()
    (variant / "config.json").symlink_to(base / "config.json")
    (variant / "result.json").write_text('{"ok": 1}')
    stamp_output(variant, "m5")
    stamp_output(variant / "config.json", "m5")
    assert (base / "config.json").read_text() == '{"model_type": "qwen4_exp"}'
    assert '"execution_device"' in (variant / "result.json").read_text()


def test_local_stamp_leaves_model_dir_files_the_job_did_not_write(queue, tmp_path):
    """gpuq --out DIR: config.json and the safetensors index were there before the job and
    stay byte-identical; only the json the job wrote is stamped (D17)."""
    import json

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type": "x"}\n')
    (model / "model.safetensors.index.json").write_text('{"weight_map": {}}\n')
    job = {
        "cmd": ["python", "x.py", "--out", str(model)],
        "cwd": str(tmp_path),
        "outputs": [],
    }
    job["out_before"] = queue._output_snapshot(job)
    (model / "result.json").write_text('{"rows": [{"tps": 1}]}\n')
    kept = {
        n: (model / n).read_bytes()
        for n in ("config.json", "model.safetensors.index.json")
    }
    queue._stamp_local_outputs(job)
    for name, data in kept.items():
        assert (model / name).read_bytes() == data
    assert json.loads((model / "result.json").read_text())["execution_device"] == "m5"


def test_remote_collect_stamps_only_files_the_job_brought_back(
    queue, monkeypatch, tmp_path
):
    """Collecting a TFB_OUT directory: a config.json already there is not stamped; the
    result json the fake rsync brings back is stamped m3 (D17)."""
    import json

    import gpuq_remote
    from gpuq_remote import Remote

    build = tmp_path / "build"
    tfb = build / "verify" / "runs" / "r" / "tfb" / "round_profile.cand-c1024-gaps"
    tfb.mkdir(parents=True)
    (tfb / "config.json").write_text('{"model_type": "x"}\n')
    (tfb / "model.safetensors.index.json").write_text('{"weight_map": {}}\n')
    cell = (
        build
        / "verify"
        / "runs"
        / "r"
        / "cells"
        / "round_profile.cand-c1024-gaps.a1.jsonl"
    )
    monkeypatch.setattr(gpuq_remote, "BUILD", str(build))
    job = dict(
        id="prof",
        cwd=MAIN_CHECKOUT,
        cmd=["env", f"TFB_OUT={tfb}", "python", "tfbench.py", "--out", str(cell)],
        env={},
        timeout_s=60,
    )
    remote = Remote(job, queue.paths.jobs / "prof.json", queue, None)
    remote_tfb = (
        remote.repo + "/.m3-home/out/verify/runs/r/tfb/round_profile.cand-c1024-gaps"
    )

    def check(cmd, **kwargs):
        if "[ -d" in " ".join(cmd):
            return "directory" if remote_tfb in " ".join(cmd) else ""
        return MAIN_CHECKOUT + "\n"

    def sync(self, src, dest, back=False, delete=True):
        if back and dest.endswith("/"):
            Path(dest, "result.json").write_text('{"rows": [{"tps": 1}]}\n')

    monkeypatch.setattr("subprocess.check_output", check)
    monkeypatch.setattr(Remote, "sync", sync)
    queue._write(queue.paths.jobs / "prof.json", job)
    kept = {
        n: (tfb / n).read_bytes()
        for n in ("config.json", "model.safetensors.index.json")
    }
    with (queue.paths.logs / "prof.log").open("w") as log:
        remote.log = log
        remote.collect()
    for name, data in kept.items():
        assert (tfb / name).read_bytes() == data
    row = json.loads((tfb / "result.json").read_text())
    assert row["device"] == "m3" and row["execution_device"] == "m3"


@pytest.mark.parametrize("cancel_before_start", [False, True])
def test_remote_worker_cancelled_while_lock_waiting(tmp_path, cancel_before_start):
    import fcntl
    import json
    import subprocess

    lock_path = tmp_path / "m3run.lock"
    pid = tmp_path / "worker.pid"
    rc = tmp_path / "worker.rc"
    unexpected = tmp_path / "must-not-run"
    payload = dict(
        env=_isolated_env(tmp_path),
        timeout=4,
        cwd=str(tmp_path),
        pid=str(pid),
        rc=str(rc),
        lock=str(lock_path),
        cmd=[
            sys.executable,
            "-c",
            f"from pathlib import Path; Path({str(unexpected)!r}).touch()",
        ],
    )
    with lock_path.open("a") as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX)
        if cancel_before_start:
            Path(str(pid) + ".cancel").touch()
        proc = subprocess.Popen(
            [sys.executable, str(DEV / "gpuq_remote_worker.py"), json.dumps(payload)]
        )
        try:
            deadline = time.monotonic() + 2
            while (
                not pid.exists() and proc.poll() is None and time.monotonic() < deadline
            ):
                time.sleep(0.01)
            Path(str(pid) + ".cancel").touch()
            fcntl.lockf(lock, fcntl.LOCK_UN)
            assert proc.wait(timeout=3) == 0
            assert rc.read_text() == "130"
            assert not unexpected.exists()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def test_remote_worker_timeout_includes_lock_wait(tmp_path):
    import fcntl
    import json
    import subprocess

    lock_path = tmp_path / "lock"
    rc = tmp_path / "rc"
    payload = dict(
        env=_isolated_env(tmp_path),
        timeout=0.1,
        cwd=str(tmp_path),
        pid=str(tmp_path / "pid"),
        rc=str(rc),
        lock=str(lock_path),
        cmd=[sys.executable, "-c", "raise SystemExit(99)"],
    )
    with lock_path.open("a") as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX)
        subprocess.run(
            [sys.executable, str(DEV / "gpuq_remote_worker.py"), json.dumps(payload)],
            check=True,
            timeout=3,
        )
    assert rc.read_text() == "124"


def test_remote_worker_lock_wait_heartbeat_and_run_time_from_admission(tmp_path):
    """A queued serve job must show progress (the stall detector kills a silent log after 5 min) and its run
    time starts when it gets the lock: 1.2 s of queue must not eat a 1 s run budget (agentcompat m3, 2026-11-26)."""
    import fcntl
    import json
    import subprocess

    lock_path = tmp_path / "lock"
    rc = tmp_path / "rc"
    payload = dict(
        env=_isolated_env(tmp_path),
        timeout=1,
        lock_wait=30,
        beat_s=0.2,
        cwd=str(tmp_path),
        pid=str(tmp_path / "pid"),
        rc=str(rc),
        lock=str(lock_path),
        cmd=[sys.executable, "-c", "import time; time.sleep(0.3); print('ran')"],
    )
    with lock_path.open("a") as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX)
        proc = subprocess.Popen(
            [sys.executable, str(DEV / "gpuq_remote_worker.py"), json.dumps(payload)],
            stdout=subprocess.PIPE,
            text=True,
        )
        time.sleep(1.2)
        fcntl.lockf(lock, fcntl.LOCK_UN)
        out, _ = proc.communicate(timeout=10)
    assert out.count("waiting for m3run.lock") >= 3, out
    assert "ran" in out
    assert rc.read_text() == "0"


def test_remote_worker_lock_wait_hard_bound(tmp_path):
    import fcntl
    import json
    import subprocess

    lock_path = tmp_path / "lock"
    rc = tmp_path / "rc"
    payload = dict(
        env=_isolated_env(tmp_path),
        timeout=100,
        lock_wait=0.3,
        cwd=str(tmp_path),
        pid=str(tmp_path / "pid"),
        rc=str(rc),
        lock=str(lock_path),
        cmd=[sys.executable, "-c", "raise SystemExit(99)"],
    )
    with lock_path.open("a") as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX)
        subprocess.run(
            [sys.executable, str(DEV / "gpuq_remote_worker.py"), json.dumps(payload)],
            check=True,
            timeout=5,
            capture_output=True,
        )
    assert rc.read_text() == "124"


def test_remote_worker_cancel_kills_descendants(tmp_path):
    import json
    import subprocess

    beat = tmp_path / "heartbeat"
    ready = tmp_path / "ready"
    pid = tmp_path / "pid"
    rc = tmp_path / "rc"
    child = f"import time\nf=open({str(beat)!r}, 'a')\nwhile True:\n f.write('x'); f.flush(); time.sleep(.02)\n"
    command = f'import subprocess,time; from pathlib import Path; subprocess.Popen([{sys.executable!r},"-c",{child!r}]); Path({str(ready)!r}).touch(); time.sleep(30)'
    payload = dict(
        env=_isolated_env(tmp_path),
        # the worker's own limit: far above a loaded host's interpreter start
        timeout=120,
        cwd=str(tmp_path),
        pid=str(pid),
        rc=str(rc),
        lock=str(tmp_path / "lock"),
        cmd=[sys.executable, "-c", command],
    )
    proc = subprocess.Popen(
        [sys.executable, str(DEV / "gpuq_remote_worker.py"), json.dumps(payload)]
    )
    try:
        # two interpreter starts: seconds on a host at load ~30 (W-GENBATCH's sweep failed a 3 s wait)
        deadline = time.monotonic() + 60
        while not (beat.exists() and ready.exists()) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready.exists() and beat.exists()
        proc.terminate()
        assert proc.wait(timeout=60) == 0
        assert rc.read_text() == "130"
        # the descendants are gone when the heartbeat stops growing: wait for that condition (a live child writes every 20 ms and never lets it hold), not a fixed sleep
        end = time.monotonic() + 30
        size = beat.stat().st_size
        while time.monotonic() < end:
            time.sleep(0.3)
            now = beat.stat().st_size
            if now == size:
                break
            size = now
        else:
            raise AssertionError(
                "the heartbeat of the descendant never stopped: the cancel left it running"
            )
        assert not pid.exists()
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=60)


def test_paired_accuracy_report_refuses_mixed_devices(monkeypatch):
    from types import SimpleNamespace

    sys.path.insert(0, str(DEV.parent / "research" / "accuracy"))
    import paired_eval

    monkeypatch.setattr(
        paired_eval,
        "arm_attempt_counts",
        lambda *a: dict(
            attempts=1, error_attempts=0, attempted_items=1, unresolved_items=0
        ),
    )
    monkeypatch.setattr(
        paired_eval,
        "load_arm",
        lambda bench, arm: {
            "q": dict(correct=True, device="m3" if arm == "ref" else "m5")
        },
    )
    args = SimpleNamespace(bench="gsm8k", ref="ref", cand="cand", field="correct")
    with pytest.raises(ValueError, match="mixed-device"):
        paired_eval.cmd_report(args)


@pytest.mark.parametrize("device", ["m3", "any"])
def test_legacy_daemon_cannot_misroute_remote_jobs(queue, monkeypatch, device):
    monkeypatch.setattr(queue, "_daemon_running", lambda: True)
    (queue.paths.root / "daemon.lock").write_text("123")
    # A stale receipt from a different daemon must not authorize the lane either.
    queue._write(
        queue.paths.root / "daemon-capabilities.json",
        {"pid": 456, "devices": ["m5", "m3"]},
    )
    with pytest.raises(ValueError, match="running daemon does not support M3"):
        queue.submit(["true"], "remote", 1, 0, device=device)
    assert not list(queue.paths.jobs.glob("*.json"))
    queue._write(
        queue.paths.root / "daemon-capabilities.json",
        {"pid": 123, "devices": ["m5", "m3"]},
    )
    assert queue.submit(["true"], "remote", 1, 0, device=device)


def test_default_m5_still_submits_to_legacy_daemon(queue, monkeypatch):
    monkeypatch.setattr(queue, "_daemon_running", lambda: True)
    assert queue.submit(["true"], "local", 1, 0)


def test_only_allowlisted_checkpoints_reach_the_laptop(monkeypatch, tmp_path):
    """A job naming a checkpoint outside M3_MODELS fails before any ssh/rsync."""
    import types

    import gpuq_remote

    monkeypatch.setattr("subprocess.check_output", lambda *a, **k: "/src/wt\n")
    calls = []
    job = dict(
        id="big",
        cwd="/src/wt",
        cmd=["python", "--model", f"{_vpaths.MODELS_PRIMARY}/Qwen3.8-27B-oQ4e-mtp"],
        env={},
        timeout_s=60,
        outputs=[],
    )
    api = types.SimpleNamespace(
        ROOT=tmp_path, _write=lambda *a: None, _read=lambda p: {}
    )
    import pytest

    with open(tmp_path / "log", "w") as log:
        r = gpuq_remote.Remote(job, tmp_path / "j.json", api, log)
        monkeypatch.setattr(r, "call", lambda *a, **k: calls.append(a))
        monkeypatch.setattr(r, "sync", lambda *a, **k: calls.append(("sync",) + a))
        with pytest.raises(ValueError, match="not allowed on the laptop"):
            r.run()
    assert calls == []  # refused before any ssh, push or rsync


def test_remote_worker_kills_tagged_child_in_own_session(tmp_path):
    """A server started with start_new_session escapes the job group; the job tag
    still reaches it (2026-10-06: a 3B server outlived its sweep job by 1.5 h)."""
    import json
    import os
    import subprocess
    import uuid

    beat = tmp_path / "heartbeat"
    ready = tmp_path / "ready"
    child = f"import time\nf=open({str(beat)!r}, 'a')\nwhile True:\n f.write('x'); f.flush(); time.sleep(.02)\n"
    command = (
        "import subprocess,time; from pathlib import Path; "
        f"subprocess.Popen([{sys.executable!r},'-c',{child!r}], start_new_session=True); "
        f"Path({str(ready)!r}).touch(); time.sleep(0.5)"
    )
    tag = "test-" + uuid.uuid4().hex
    payload = dict(
        env={**os.environ, "TMPDIR": str(tmp_path), "GPUQ_JOB_ID": tag},
        timeout=10,
        cwd=str(tmp_path),
        pid=str(tmp_path / "pid"),
        rc=str(tmp_path / "rc"),
        lock=str(tmp_path / "lock"),
        cmd=[sys.executable, "-c", command],
    )
    proc = subprocess.run(
        [sys.executable, str(DEV / "gpuq_remote_worker.py"), json.dumps(payload)],
        timeout=10,
    )
    try:
        assert proc.returncode == 0 and ready.exists()
        time.sleep(0.2)
        size = beat.stat().st_size
        time.sleep(0.2)
        assert beat.stat().st_size == size, "escaped child still running"
    finally:
        out = subprocess.run(
            ["ps", "eww", "-ax", "-o", "pid=,command="], capture_output=True, text=True
        ).stdout
        for line in out.splitlines():
            if "GPUQ_JOB_ID=" + tag in line:
                with contextlib.suppress(Exception):
                    os.kill(int(line.split()[0]), 9)


def test_cleanup_script_kills_by_tag():
    from gpuq_remote import kill_tagged_script

    script = kill_tagged_script("1006-x")
    assert "GPUQ_JOB_ID=1006-x" in script and "kill -9" in script


def test_m3_waits_for_idle_laptop(queue, monkeypatch):
    """The laptop is borrowed: the M3 lane waits until its owner has been away a while."""
    monkeypatch.setenv("GPUQ_M3_IDLE_S", "300")
    monkeypatch.setattr(queue, "_m3_idle_cache", {"at": -1e9, "ok": False})
    queue.submit(["true"], "m3", 1, 0, device="m3")
    probes = []

    def probe(idle):
        def run(env):
            probes.append(idle)
            return idle

        return run

    assert queue._m3_owner_idle(now=0.0, probe=probe(12)) is False
    # cached for a minute: no second ssh
    assert queue._m3_owner_idle(now=30.0, probe=probe(999)) is False
    assert probes == [12]
    assert queue._m3_owner_idle(now=61.0, probe=probe(None)) is False  # unknown = busy
    assert queue._m3_owner_idle(now=122.0, probe=probe(301)) is True
    assert queue._read(queue.paths.root / "m3-idle.json")["dispatch"] is True


def test_m3_idle_probe_only_when_m3_work_waits(queue, monkeypatch):
    monkeypatch.setenv("GPUQ_M3_IDLE_S", "300")
    monkeypatch.setattr(queue, "_m3_idle_cache", {"at": -1e9, "ok": False})
    queue.submit(["true"], "m5-only", 1, 0)

    def boom(env):
        raise AssertionError("probed with no M3 work pending")

    assert queue._m3_owner_idle(now=0.0, probe=boom) is False


def test_m3_lane_not_dispatched_while_owner_active(queue, monkeypatch):
    monkeypatch.setenv("GPUQ_M3_IDLE_S", "300")
    monkeypatch.setattr(queue, "_m3_idle_cache", {"at": -1e9, "ok": False})
    import gpuq_remote

    monkeypatch.setattr(gpuq_remote, "user_idle_s", lambda env: 5)
    ran = []
    monkeypatch.setattr(
        queue, "_execute", lambda job, path, gate: ran.append(job["id"])
    )
    monkeypatch.setattr(queue, "POLL_S", 0.01)
    monkeypatch.setattr(queue, "IDLE_EXIT_S", 0.03)
    jid = queue.submit(["true"], "m3", 1, 0, device="m3")
    path = queue.paths.jobs / (jid + ".json")
    # The daemon must have looked at the M3 job with the owner active several times before the
    # "never dispatched" claim means anything: count the idle checks, not elapsed time.
    checks = []
    enough = threading.Event()
    real_idle = queue._m3_owner_idle

    def counting_idle(*a, **k):
        out = real_idle(*a, **k)
        checks.append(out)
        if len(checks) >= 5:
            enough.set()
        return out

    monkeypatch.setattr(queue, "_m3_owner_idle", counting_idle)
    t = threading.Thread(target=queue.daemon, daemon=True)
    t.start()
    try:
        assert enough.wait(30)
        assert ran == [] and set(checks) == {False}
        assert queue._read(path)["state"] == "pending"
    finally:
        # The pending job keeps the daemon from ever idling out: cancel it so the loop returns, and
        # wait for that. A daemon thread left polling a module-global queue dir disturbed the gpuq
        # tests that ran later in the same worker (test_gpuq_idle read counts, test_gpuq_hold picks).
        queue._patch_job(path, state="cancelled")
        t.join(timeout=30)
    assert not t.is_alive()


def test_user_idle_probe_parses_and_fails_closed():
    from types import SimpleNamespace

    from gpuq_remote import user_idle_s

    ok = lambda *a, **k: SimpleNamespace(returncode=0, stdout="412\n")  # noqa: E731
    down = lambda *a, **k: SimpleNamespace(returncode=255, stdout="")  # noqa: E731
    assert user_idle_s({}, run=ok) == 412
    assert user_idle_s({}, run=down) is None


def test_remote_rc_read_retries_ssh_connection_failures_only():
    import subprocess

    from gpuq_remote import read_remote_rc

    calls, slept = [], []

    def flaky(cmd, **kw):
        calls.append(cmd)
        if len(calls) < 3:
            raise subprocess.CalledProcessError(255, cmd)  # banner timeout
        return "0\n"

    assert read_remote_rc(["ssh"], run=flaky, sleep=slept.append) == 0
    assert len(calls) == 3 and slept == [5, 15]

    def missing(cmd, **kw):
        raise subprocess.CalledProcessError(1, cmd)  # no rc file: the job really failed

    with pytest.raises(subprocess.CalledProcessError):
        read_remote_rc(["ssh"], run=missing, sleep=slept.append)
    assert slept == [5, 15]

    def down(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 20)

    with pytest.raises(subprocess.TimeoutExpired):
        read_remote_rc(["ssh"], run=down, sleep=lambda s: None)


def test_m3_space_guard_counts_only_new_checkpoints():
    from gpuq_remote import M3_MIN_FREE_GIB, space_needed, space_ok

    models = {"/m/a": "/r/a", "/m/b": "/r/b"}
    sizes = {"/m/a": 5 * 2**30, "/m/b": 2 * 2**30}
    need = space_needed(models, ["have", "new"], size=sizes.__getitem__)
    assert need == 2 * 2**30
    gib = 2**30
    assert space_ok((M3_MIN_FREE_GIB + 2) * gib, need)
    assert not space_ok((M3_MIN_FREE_GIB + 1) * gib, need)


def test_m3_refuses_unlisted_checkpoint_at_submit(queue, monkeypatch):
    """A Flash-Next checkpoint is refused when it is submitted, not after dispatch
    (2026-10-29: device=m3 jobs failed with rc=None after their lane was chosen)."""
    monkeypatch.setenv("GPUQ_NO_PREFLIGHT", "1")
    flash = f"{_vpaths.MODELS_PRIMARY}/Qwen3.8-Flash-Next-oQ2.5e-mtp"
    with pytest.raises(ValueError, match="not allowed on the laptop"):
        queue.submit(["true", "--model", flash], "fn-m3", 1, 0, device="m3")
    assert not list(queue.paths.jobs.glob("*.json"))
    jid = queue.submit(["true", "--model", flash], "fn-any", 1, 0, device="any")
    row = queue._read(queue.paths.jobs / (jid + ".json"))
    assert row["m3_refused"] == ["Qwen3.8-Flash-Next-oQ2.5e-mtp"]
    # an `any` job that only the M5 can run is never claimed by the laptop lane
    assert not queue._m3_eligible(row)
    small = queue.submit(
        ["true", "--model", f"{_vpaths.MODELS_PRIMARY}/Qwen3.5-0.8B-MLX-bf16"],
        "small-m3",
        1,
        0,
        device="m3",
    )
    assert queue._read(queue.paths.jobs / (small + ".json")).get("m3_refused") == []


VERIFY_TREE = f"{_vpaths.BUILD_ROOT}/verify/trees/c9e958814adf"
OTHER_TREE = f"{_vpaths.BUILD_ROOT}/verify/trees/9f4397455664"
MAIN_CHECKOUT = f"{_vpaths.MAIN_CHECKOUT}"


def _toplevel_of(*args, **kwargs):
    # `git -C <dir> rev-parse --show-toplevel`: every checkout (tree or main) is its own top
    return args[0][2] + "\n"


def test_verify_tree_job_maps_tree_into_m3_worktree(monkeypatch):
    """A yv smoke cell runs code from its verify tree, not the cwd's checkout: the laptop
    must sync and map that tree (2026-11-11: tfbench.py missing on the laptop, every smoke
    cell routed to M3 failed)."""
    from gpuq_remote import mapped, paths, run_cwd

    monkeypatch.setattr("subprocess.check_output", _toplevel_of)
    job = dict(
        id="smoke",
        cwd=MAIN_CHECKOUT,
        cmd=[
            MAIN_CHECKOUT + "/.venv/bin/python",
            VERIFY_TREE + "/scripts/research/tfbench.py",
            "--out",
            f"{_vpaths.BUILD_ROOT}/verify/out.jsonl",
        ],
        env={"TFB_YUNSHU_SRC": VERIFY_TREE + "/python"},
    )
    top, wt, pairs, _ = paths(job, "/remote")
    assert top == VERIFY_TREE
    assert mapped(job["cmd"][1], pairs) == wt + "/scripts/research/tfbench.py"
    assert mapped(job["env"]["TFB_YUNSHU_SRC"], pairs) == wt + "/python"
    assert mapped(job["cmd"][0], pairs) == "/remote/.venv/bin/python"
    assert run_cwd(job, top, wt, pairs) == wt


def test_two_verify_trees_refuse_m3(queue, monkeypatch):
    """One M3 job syncs one source tree; a job naming two trees is refused at submit."""
    from gpuq_remote import paths

    monkeypatch.setenv("GPUQ_NO_PREFLIGHT", "1")
    monkeypatch.setattr("subprocess.check_output", _toplevel_of)
    cmd = ["true", VERIFY_TREE + "/a.py", OTHER_TREE + "/b.py"]
    with pytest.raises(ValueError, match="verify tree"):
        paths(dict(id="two", cwd=MAIN_CHECKOUT, cmd=cmd, env={}), "/remote")
    with pytest.raises(ValueError, match="verify tree"):
        queue.submit(cmd, "two-trees", 1, 0, device="m3")
    assert not list(queue.paths.jobs.glob("*.json"))
    jid = queue.submit(cmd, "two-trees-any", 1, 0, device="any")
    row = queue._read(queue.paths.jobs / (jid + ".json"))
    assert row["m3_refused"] and not queue._m3_eligible(row)
    one = queue.submit(["true", VERIFY_TREE + "/a.py"], "one-tree", 1, 0, device="any")
    assert queue._read(queue.paths.jobs / (one + ".json")).get("m3_refused") == []


def test_interposer_under_build_is_copied_as_job_input(monkeypatch, tmp_path):
    """A DYLD_INSERT_LIBRARIES dylib under BUILD (an output-only dir on the laptop) maps to a
    copied input, so the round profile's gpu_window finds its metalrt_trace path there."""
    import gpuq_remote

    build = tmp_path / "build"
    (build / "metalrt").mkdir(parents=True)
    dylib = build / "metalrt" / "libmetalrt_trace2.dylib"
    dylib.write_bytes(b"x")
    monkeypatch.setattr(gpuq_remote, "BUILD", str(build))
    monkeypatch.setattr("subprocess.check_output", _toplevel_of)
    job = dict(
        id="prof",
        cwd=MAIN_CHECKOUT,
        cmd=["python", "--env", f"DYLD_INSERT_LIBRARIES={dylib}"],
        env={},
    )
    _, _, pairs, _ = gpuq_remote.paths(job, "/remote")
    mapped_arg = gpuq_remote.mapped(job["cmd"][2], pairs)
    assert mapped_arg == (
        "DYLD_INSERT_LIBRARIES=/remote/.m3-home/inputs/libmetalrt_trace2.dylib"
    )
    assert gpuq_remote.input_files(job["cmd"], job["env"], "/remote") == {
        str(dylib): "/remote/.m3-home/inputs/libmetalrt_trace2.dylib"
    }


def test_m3_refuses_interposer_without_arm64_slice(monkeypatch, tmp_path):
    import gpuq_remote

    dylib = tmp_path / "libmetalrt_trace2.dylib"
    dylib.write_bytes(b"x")
    monkeypatch.setattr(gpuq_remote, "BUILD", str(tmp_path))
    cmd = [f"DYLD_INSERT_LIBRARIES={dylib}"]
    monkeypatch.setattr("subprocess.check_output", lambda *a, **k: "x86_64\n")
    reasons = gpuq_remote.m3_input_refusals(cmd, {})
    assert reasons and "no arm64 slice" in reasons[0]
    monkeypatch.setattr("subprocess.check_output", lambda *a, **k: "arm64 arm64e\n")
    assert gpuq_remote.m3_input_refusals(cmd, {}) == []


def test_tfbench_prompt_directory_is_copied_as_job_input(monkeypatch, tmp_path):
    """tfbench reads prompts from TFB_WORK (BUILD/tfnew); the laptop needs that directory copied."""
    import gpuq_remote

    prompts = tmp_path / "tfnew" / "prompts"
    prompts.mkdir(parents=True)
    (prompts / "prose-1024.txt").write_text("x")
    monkeypatch.setattr(gpuq_remote, "BUILD", str(tmp_path))
    cmd = ["env", f"TFB_WORK={prompts.parent}", "python"]
    assert gpuq_remote.input_files(cmd, {}, "/remote") == {
        str(prompts.parent): "/remote/.m3-home/inputs/tfnew"
    }
    monkeypatch.setattr("subprocess.check_output", lambda *a, **k: "x86_64\n")
    assert gpuq_remote.m3_input_refusals(cmd, {}) == []  # directories are not dylibs


def test_tfb_out_directory_is_collected_back(queue, monkeypatch, tmp_path):
    """The round profile reads its engine logs from TFB_OUT/out, and no --out names them: a
    collect with the cell file alone left the logs on the laptop (2026-11-12, 18 GPU-min lost)."""
    import gpuq_remote
    from gpuq_remote import Remote

    build = tmp_path / "build"
    tfb = build / "verify" / "runs" / "r" / "tfb" / "round_profile.cand-c1024-gaps"
    cell = (
        build
        / "verify"
        / "runs"
        / "r"
        / "cells"
        / "round_profile.cand-c1024-gaps.a1.jsonl"
    )
    monkeypatch.setattr(gpuq_remote, "BUILD", str(build))
    monkeypatch.setattr("subprocess.check_output", _toplevel_of)
    job = dict(
        id="prof",
        cwd=MAIN_CHECKOUT,
        cmd=["env", f"TFB_OUT={tfb}", "python", "tfbench.py", "--out", str(cell)],
        env={},
        timeout_s=60,
    )
    remote = Remote(job, queue.paths.jobs / "prof.json", queue, None)
    remote_tfb = (
        remote.repo + "/.m3-home/out/verify/runs/r/tfb/round_profile.cand-c1024-gaps"
    )
    log_name = "server-yunshu-decode-0-round_profile-cand-c1024-gaps.log"
    copies = []

    def check(cmd, **kwargs):
        if "[ -d" in " ".join(cmd):  # the collect probe: a directory only for TFB_OUT
            return "directory" if remote_tfb in " ".join(cmd) else ""
        return f"{_vpaths.MAIN_CHECKOUT}\n"

    def sync(self, src, dest, back=False, delete=True):
        copies.append((src, dest, back))
        if back and dest.endswith("/"):
            Path(dest, "out").mkdir(parents=True, exist_ok=True)
            Path(dest, "out", log_name).write_text("engine log\n")
        elif back:
            Path(dest).write_text('{"complete": true}\n')

    monkeypatch.setattr("subprocess.check_output", check)
    monkeypatch.setattr(Remote, "sync", sync)
    path = queue.paths.jobs / "prof.json"
    queue._write(path, job)
    with (queue.paths.logs / "prof.log").open("w") as log:
        remote.log = log
        remote.collect()
    assert (tfb / "out" / log_name).read_text() == "engine log\n"
    back = [c for c in copies if c[2]]
    assert any(
        src.endswith(remote_tfb + "/") and dest == str(tfb) + "/"
        for src, dest, _ in back
    )
    assert any(src.endswith(cell.name) for src, _, _ in back)


def _git(cwd, *args):
    import subprocess

    subprocess.run(
        ["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
    )


@pytest.fixture
def checkouts(tmp_path, monkeypatch):
    """A main checkout with one tracked file and a detached worktree of it (real git)."""
    main = (tmp_path / "main").resolve()
    main.mkdir()
    _git(main, "init", "-q")
    (main / "a.py").write_text("x = 1\n")
    _git(main, "add", "a.py")
    _git(main, "commit", "-q", "-m", "init")
    wt = (tmp_path / "wt").resolve()
    _git(main, "worktree", "add", "-q", "--detach", str(wt))
    monkeypatch.setenv("GPUQ_NO_PREFLIGHT", "1")
    return main, wt


def test_worktree_job_with_tracked_sources_stays_on_laptop(
    queue, checkouts, monkeypatch
):
    """A worktree cwd whose named files are tracked in that worktree still goes to M3."""
    _, wt = checkouts
    monkeypatch.chdir(wt)
    jid = queue.submit(["true", str(wt / "a.py")], "wt-clean", 1, 0, device="any")
    row = queue._read(queue.paths.jobs / (jid + ".json"))
    assert row["m3_refused"] == []
    assert queue._m3_eligible(row)


def test_named_path_in_other_checkout_keeps_any_job_off_laptop(
    queue, checkouts, monkeypatch
):
    """A worktree job that names a file of the main checkout: the laptop would run the main
    checkout's stale copy (or fail rc=4), so the any job stays on M5."""
    main, wt = checkouts
    monkeypatch.chdir(wt)
    jid = queue.submit(["true", str(main / "a.py")], "cross", 1, 0, device="any")
    row = queue._read(queue.paths.jobs / (jid + ".json"))
    assert row["m3_refused"] and not queue._m3_eligible(row)
    with pytest.raises(ValueError, match="not the job's source tree"):
        queue.submit(["true", str(main / "a.py")], "cross-m3", 1, 0, device="m3")
    assert len(list(queue.paths.jobs.glob("*.json"))) == 1


def test_untracked_test_file_keeps_any_job_off_laptop(queue, checkouts, monkeypatch):
    """A test file not yet committed is absent from the laptop's sync (rc=4 there)."""
    main, _ = checkouts
    new = main / "test_new.py"
    new.write_text("def test_x():\n    pass\n")
    monkeypatch.chdir(main)
    jid = queue.submit(["true", str(new)], "untracked", 1, 0, device="any")
    row = queue._read(queue.paths.jobs / (jid + ".json"))
    assert row["m3_refused"] and not queue._m3_eligible(row)
    with pytest.raises(ValueError, match="untracked"):
        queue.submit(["true", str(new)], "untracked-m3", 1, 0, device="m3")


def test_runtime_data_inside_checkout_home_does_not_refuse(
    queue, checkouts, monkeypatch
):
    """ci-local runs the suite in a clean checkout with HOME and pytest tmp dirs inside it: data a
    test writes there (extensionless telemetry/out/quiet, a .jsonl) is not a source file the laptop
    must run, so it must not refuse the job (2026-11-12 ci-local: 17 failures on this rule)."""
    main, _ = checkouts
    run = main / "home" / "tmp" / "sandbox1"
    (run / "out").mkdir(parents=True)
    (run / "telemetry").write_text("t\n")
    (run / "quiet").write_text("q\n")
    (run / "rows.jsonl").write_text("{}\n")
    monkeypatch.chdir(main)
    args = [str(run / "telemetry"), str(run / "out"), str(run / "rows.jsonl")]
    jid = queue.submit(["true", *args], "runtime-data", 1, 0, device="any")
    row = queue._read(queue.paths.jobs / (jid + ".json"))
    assert row["m3_refused"] == []
    assert queue._m3_eligible(row)


def test_clean_main_checkout_job_still_goes_to_laptop(queue, checkouts, monkeypatch):
    """Regression guard: tracked files of the main checkout, a checkpoint and a .venv
    interpreter (mapped to the laptop's venv) do not refuse an any job."""
    main, _ = checkouts
    monkeypatch.chdir(main)
    monkeypatch.setenv("PATH", f"{main}/scripts/dev:/usr/bin:/bin")
    model = f"{_vpaths.MODELS_PRIMARY}/Qwen3.5-0.8B-MLX-bf16"
    cmd = [str(main / ".venv/bin/python"), str(main / "a.py"), "--model", model]
    jid = queue.submit(cmd, "clean", 1, 0, device="any")
    row = queue._read(queue.paths.jobs / (jid + ".json"))
    assert row["m3_refused"] == []
    assert queue._m3_eligible(row)


def test_other_repo_paths_do_not_refuse(queue, checkouts, tmp_path, monkeypatch):
    """A job naming a checkout of another repo (Homebrew, a plugin) is not a source-tree mismatch."""
    main, _ = checkouts
    other = (tmp_path / "other").resolve()
    other.mkdir()
    _git(other, "init", "-q")
    (other / "b.py").write_text("y = 2\n")
    monkeypatch.chdir(main)
    jid = queue.submit(["true", str(other / "b.py")], "other", 1, 0, device="any")
    row = queue._read(queue.paths.jobs / (jid + ".json"))
    assert row["m3_refused"] == []


def test_verify_tree_job_may_name_the_main_checkout_harness(monkeypatch):
    """yv runs its harness (scripts/) from the main checkout and the engine from the verify tree;
    the laptop keeps its own main checkout at that path. The 2026-11-12 refusal rule rejected
    every yv --device m3 run ('scripts/dev/.. is in <main>, not the job's source tree')."""
    import gpuq_remote

    # a fixed main checkout outside BUILD: the test must not depend on where it runs from (a yv
    # preflight runs it inside a verify tree, which VERIFY_TREE_RE would count as a second tree)
    main = "/Users/test/Yunshu"
    monkeypatch.setattr(gpuq_remote, "__file__", main + "/scripts/dev/gpuq_remote.py")
    tree = gpuq_remote.BUILD + "/verify/trees/abc123"
    common = "/common/.git"
    tops = {main: (main, common), tree: (tree, common)}

    def checkout(path, cache):
        for top, found in tops.items():
            if path == top or path.startswith(top + "/"):
                return found
        return None

    monkeypatch.setattr(gpuq_remote, "_checkout", checkout)
    monkeypatch.setattr(gpuq_remote, "_tracked", lambda src, path: True)
    cmd = [
        f"{main}/.venv/bin/python",
        f"{main}/scripts/dev/yunshu-verify",
        f"{tree}/python",
    ]
    env = {"PYTHONPATH": f"{main}/scripts/dev/..:{tree}/python"}
    assert gpuq_remote.source_tree_refusals(cmd, env, main) == []
    # a second checkout that is neither the main one nor the job's tree still refuses
    other = f"{_vpaths.BUILD_ROOT}/wt-x"
    tops[other] = (other, common)
    assert gpuq_remote.source_tree_refusals(cmd + [f"{other}/a.py"], env, main)


def test_m3_runtime_dirs_in_helper_checkout_are_not_sources(monkeypatch):
    """m3run keeps the laptop's runtime state (.m3-home: HOME, TMPDIR, M3_MODELS, the test
    session's devroot; .uv-cache) inside its Yunshu checkout, while the job's source is a worktree
    under .m3-wt/. Those paths are not source, so they must not refuse the job (2026-11-15: eight
    M3 gpuq tests failed on the helper with 'M3 cannot see the job's sources')."""
    import gpuq_remote

    main = "/Users/test/Yunshu"
    monkeypatch.setattr(gpuq_remote, "__file__", main + "/scripts/dev/gpuq_remote.py")
    tree = main + "/.m3-wt/wt-fixmain"
    common = main + "/.git"
    tops = {main: (main, common), tree: (tree, common)}

    def checkout(path, cache):
        for top in sorted(tops, key=len, reverse=True):  # the nearest checkout wins
            if path == top or path.startswith(top + "/"):
                return tops[top]
        return None

    monkeypatch.setattr(gpuq_remote, "_checkout", checkout)
    monkeypatch.setattr(gpuq_remote, "_tracked", lambda src, path: True)
    cmd = [f"{tree}/.venv/bin/python", "-m", "pytest", f"{tree}/tests/unit"]
    env = {
        "M3_MODELS": f"{main}/.m3-home/models",
        "YV_ROOT": f"{main}/.m3-home/tmp/yunshu-unit-devroot-x/verify",
        "AGENTIC_BUILD": f"{main}/.m3-home/tmp/yunshu-unit-devroot-x/agentic",
        "UV_CACHE": f"{main}/.uv-cache",
    }
    assert gpuq_remote.source_tree_refusals(cmd, env, tree) == []
    # the wrappers' location variables name the main checkout from every worktree: not job sources
    env["YVP_MAIN_CHECKOUT"] = env["YVP_M3_REPO"] = main
    assert gpuq_remote.source_tree_refusals(cmd, env, tree) == []
    del env["YVP_MAIN_CHECKOUT"], env["YVP_M3_REPO"]
    # a path in the helper checkout outside the runtime dirs is still refused
    env["LEFTOVER"] = f"{main}/scripts/dev/gpuq.py"
    assert gpuq_remote.source_tree_refusals(cmd, env, tree)


def test_job_env_drops_agent_session_credentials():
    """12-15: CLAUDE_CODE_MESSAGING_TOKEN sat in every gpuq job record (plain JSON on a shared disk)."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "gpuq_env_mod",
        Path(__file__).resolve().parents[2] / "scripts" / "dev" / "gpuq.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    env = mod._job_env(
        {
            "PATH": "/bin",
            "HOME": "/h",
            "YUNSHU_DRAFT": "off",
            "TFB_OUT": "/o",
            "YUNSHU_AUTH_DISABLED": "true",
            "HF_HUB_OFFLINE": "1",
            "HF_TOKEN": "secret",
            "YUNSHU_AUTH_TOKEN": "secret",
            "ANTHROPIC_AUTH_TOKEN": "secret",
            "ANTHROPIC_CUSTOM_HEADERS": "secret",
            "OPENAI_API_KEY": "secret",
            "CLAUDE_CODE_MESSAGING_TOKEN": "secret",
            "XDG_SESSION_ID": "1",
            "GIT_ASKPASS": "/x",
            "SOMETHING_ELSE": "1",
        }
    )
    assert env == {
        "PATH": "/bin",
        "HOME": "/h",
        "YUNSHU_DRAFT": "off",
        "TFB_OUT": "/o",
        "YUNSHU_AUTH_DISABLED": "true",
        "HF_HUB_OFFLINE": "1",
    }
    asked = mod._job_env({"SOMETHING_ELSE": "1", "GPUQ_ENV_PASS": "SOMETHING_ELSE"})
    assert asked == {"SOMETHING_ELSE": "1", "GPUQ_ENV_PASS": "SOMETHING_ELSE"}


def test_failed_remote_collection_still_records_device(queue, monkeypatch, tmp_path):
    import json

    from gpuq_remote import Remote

    output = tmp_path / "output"
    output.mkdir()
    job = dict(id="failed-fetch", cwd=MAIN_CHECKOUT, cmd=["true"], env={}, timeout_s=60)
    remote = Remote(job, queue.paths.jobs / "failed-fetch.json", queue, None)

    def offline(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr("subprocess.check_output", offline)
    with pytest.raises(RuntimeError, match="offline"):
        remote.collect(outputs=[(str(output), "/remote/output")])
    receipt = json.loads((output / "gpuq_device.json").read_text())
    assert receipt["job_id"] == "failed-fetch"
    assert receipt["device"] == "m3" and receipt["files"] == []
