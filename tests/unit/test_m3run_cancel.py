"""m3run propagates SIGINT / SIGTERM / SIGHUP to the helper and has --cancel: killing the local wrapper left the remote run holding the helper's lock for hours (a mistaken 2 h census
held every worker's M3). Tested against a fake remote (M3RUN_SSH) and a fake `git push`."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# the env var: a check against an older script
M3RUN = Path(os.environ.get("M3RUN_UNDER_TEST") or ROOT / "scripts" / "dev" / "m3run")

FAKE_SSH = """#!/bin/bash
# a fake helper: logs every command; "the run" prints its running line and sleeps; the kill / cancel scripts are only logged
cmd="${@: -1}"
printf '%s\\n----\\n' "$cmd" >> "$FAKE_LOG"
case "$cmd" in
  *"echo \\"m3run: running"*) echo "m3run: running (job fake)"; echo "$$ $PPID" > "$FAKE_RUN_PID"; exec sleep 120 ;;
  *"state=running"*) if [ -n "$FAKE_EXEC" ]; then eval "$cmd"; exit $?; fi; echo "m3run: cancelling fake"; exit "${FAKE_CANCEL_RC:-0}" ;;
esac
exit 0
"""

FAKE_GIT = """#!/bin/bash
for a in "$@"; do [ "$a" != push ] || exit 0; done
exec git "$@"
"""


def reap_recorded(pid_file: Path) -> None:
    """The only process this file may end is the fake run it recorded itself (pid + parent pid + command all match).
    Never by name or command shape: other agents run their own `sleep 120` loops, and a recycled pid must not be hit."""
    if not pid_file.exists():
        return
    pid, ppid = (int(x) for x in pid_file.read_text().split())
    out = subprocess.run(
        ["ps", "-o", "ppid=,command=", "-p", str(pid)], capture_output=True, text=True
    ).stdout.split(None, 1)
    if len(out) == 2 and int(out[0]) == ppid and out[1].strip() == "sleep 120":
        os.kill(pid, signal.SIGTERM)


@pytest.fixture
def remote(tmp_path, request):
    (tmp_path / "ssh").write_text(FAKE_SSH)
    (tmp_path / "git").write_text(FAKE_GIT)
    for f in ("ssh", "git"):
        (tmp_path / f).chmod(0o755)
    (tmp_path / "key").write_text("k")
    env = {
        **os.environ,
        "M3RUN_SSH": str(tmp_path / "ssh"),
        "GIT_BIN": str(tmp_path / "git"),
        "M3_HOST": "fake@helper",
        "M3_KEY": str(tmp_path / "key"),
        "M3_REPO": "/helper/repo",
        "FAKE_LOG": str(tmp_path / "log"),
        "FAKE_RUN_PID": str(tmp_path / "runpid"),
    }
    request.addfinalizer(lambda: reap_recorded(tmp_path / "runpid"))
    return tmp_path, env


def wait_for(path: Path, timeout=90.0):
    t0 = time.time()
    while not path.exists():
        assert time.time() - t0 < timeout, f"{path} never appeared"
        time.sleep(0.2)


@pytest.mark.parametrize(
    ("sig", "rc"), [(signal.SIGTERM, 143), (signal.SIGINT, 130), (signal.SIGHUP, 129)]
)
def test_a_signal_to_the_wrapper_kills_the_remote_run_and_the_local_pipeline(
    remote, sig, rc
):
    tmp, env = remote
    p = subprocess.Popen(
        [str(M3RUN), "--committed", "--no-cache", "--", "true"],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        # ci-local starts pytest as a background job of a non-interactive sh, which inherits SIGINT as ignored; the wrapper under test
        # must see the default disposition (a user's Ctrl-C), or the SIGINT case never ends. SIGHUP too: a gpuq job's command
        # runs with SIGHUP ignored (the job survives its terminal), so under the release ci-local job the wrapper never saw
        # the hang-up and the [1-129] case timed out twice on 12-17 (it passes on the M3, where HUP keeps its default)
        preexec_fn=lambda: (
            signal.signal(signal.SIGINT, signal.SIG_DFL),
            signal.signal(signal.SIGHUP, signal.SIG_DFL),
        ),
    )
    wait_for(tmp / "runpid")
    run_pid = int((tmp / "runpid").read_text().split()[0])
    p.send_signal(sig)
    assert p.wait(timeout=90) == rc  # 24 pytest workers share the CPU in ci-local
    log = (tmp / "log").read_text()
    assert (
        "signalled; cancelling" in (p.stdout.read() if p.stdout else "")
        or "kill -TERM" in log
    )
    assert log.count("kill -TERM") >= 1, (
        "the remote kill script (by the recorded pid) ran on the helper"
    )
    # the local fake-ssh child (the run) is gone too
    with pytest.raises(ProcessLookupError):
        for _ in range(50):
            os.kill(run_pid, 0)
            time.sleep(0.1)
        os.kill(run_pid, 0)
        pytest.fail("the local ssh child outlived the wrapper")


def test_cancel_kills_the_running_helper_job_by_recorded_pid_only(remote):
    tmp, env = remote
    r = subprocess.run(
        [str(M3RUN), "--cancel"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0 and "cancelling fake" in r.stdout
    script = (tmp / "log").read_text()
    assert (
        "state=running" in script
        and "pgrep -P" in script
        and "kill -TERM" in script
        and "m3run-jobs" in script
    )
    assert "pkill" not in script and "killall" not in script, (
        "never by name: only the recorded process tree of an m3run job"
    )
    assert "rm -f --" in script, "the record of the killed run is removed"


def test_cancel_can_name_one_job_and_returns_the_helper_status(remote):
    tmp, env = remote
    env = {**env, "FAKE_CANCEL_RC": "3"}
    r = subprocess.run(
        [str(M3RUN), "--cancel", "1795908598-5588-3898"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 3
    assert "1795908598-5588-3898" in (tmp / "log").read_text()


def test_the_census_chains_need_an_explicit_request_on_the_bench_machine(
    monkeypatch, request
):
    """A broad pytest run on the machine that holds the census must not start the 2 h chains by collecting them (W-ZEROADAPT, 11-30)."""
    # Re-executing conftest also changes HOME and installs new CPU-only MLX wrappers.
    # Exercise the plugin pytest already loaded, with its session setup intact.
    mod = request.config.pluginmanager.get_plugin(str(ROOT / "tests/unit/conftest.py"))
    assert mod is not None

    class Cfg:
        def __init__(self, m=""):
            self.m = m

        def getoption(self, name, default=None):
            return self.m

    monkeypatch.delenv("YUNSHU_TEST_FULLCMP_E2E", raising=False)
    assert mod._fullcmp_e2e_requested(Cfg("")) is False
    assert mod._fullcmp_e2e_requested(Cfg("fullcmp_e2e")) is True
    monkeypatch.setenv("YUNSHU_TEST_FULLCMP_E2E", "1")
    assert mod._fullcmp_e2e_requested(Cfg("")) is True
    monkeypatch.setenv("YUNSHU_TEST_FULLCMP_E2E", "0")
    assert mod._fullcmp_e2e_requested(Cfg("")) is False


@pytest.mark.skipif(
    sys.platform != "darwin", reason="the helper is a Mac (stat -f, ps etime)"
)
def test_cancel_without_a_job_touches_only_this_worktrees_live_run(remote, tmp_path):
    """Real cancel script against a temp repo: this worktree's live run dies; another worktree's run and a stale (dead-pid) record are not signalled."""
    tmp, env = remote
    repo = tmp / "helper-repo"
    jobs = repo / ".m3-home" / "m3run-jobs"
    jobs.mkdir(parents=True)
    own_wt = str(repo / ".m3-wt" / ROOT.name)
    # only these two, started here, are ever ended here
    procs = {k: subprocess.Popen(["sleep", "300"]) for k in ("own", "other")}
    done = subprocess.Popen(["true"])
    done.wait()
    try:
        for name, pid, wt in (
            ("own", procs["own"].pid, own_wt),
            ("other", procs["other"].pid, str(repo / ".m3-wt" / "someone-else")),
            ("dead", done.pid, own_wt),
        ):
            (jobs / name).write_text(
                f"id={name}\nstate=running\npid={pid}\nwt={wt}\ncmd=x\n"
            )
        r = subprocess.run(
            [str(M3RUN), "--cancel"],
            cwd=ROOT,
            env={**env, "M3_REPO": str(repo), "FAKE_EXEC": "1"},
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r.returncode == 0, r.stderr
        assert "cancelling own" in r.stdout and "record dead is stale" in r.stdout
        assert procs["own"].wait(timeout=20) is not None, (
            "this worktree's run was ended"
        )
        assert procs["other"].poll() is None, "another worktree's run was left alone"
        assert (
            (jobs / "other").exists()
            and not (jobs / "own").exists()
            and not (jobs / "dead").exists()
        )
    finally:
        for pr in procs.values():
            if pr.poll() is None:
                pr.terminate()
                pr.wait(timeout=10)


def test_the_log_preserves_command_arguments_and_file_order(remote):
    tmp, env = remote
    argv = [
        "python",
        "-m",
        "pytest",
        "tests/unit/test_z.py",
        "tests/unit/test_a.py",
        "-k",
        "a or b",
        "line\nbreak",
        "$(touch should-not-exist)",
    ]
    # Refuse before shipping; this only exercises the local log, never the helper.
    result = subprocess.run(
        [str(M3RUN), "--also-tree", "lower=HEAD", "--", *argv],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 2, result.stderr
    command = next(
        line.removeprefix("m3run: command: ")
        for line in result.stderr.splitlines()
        if line.startswith("m3run: command: ")
    )
    decoded = subprocess.run(
        ["bash", "-c", 'eval "set -- $1"; printf "%s\\0" "$@"', "_", command],
        cwd=tmp,
        capture_output=True,
        check=True,
    )
    assert decoded.stdout.decode().split("\0")[:-1] == argv
    indices = [
        line.split("=", 1)[0]
        for line in result.stderr.splitlines()
        if line.startswith("m3run: argv[")
    ]
    assert indices == [f"m3run: argv[{i}]" for i in range(len(argv))]
    assert not (tmp / "should-not-exist").exists()
    assert not (tmp / "log").exists(), "no request went to the helper"
