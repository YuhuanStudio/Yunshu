"""CPU checks of scripts/research/console_real_server.py before its first GPU job."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from tests.support.harness_path import harness_path, load_script

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = harness_path() / "console_real_server.py"


def load():
    return load_script("console_real_server", SCRIPT)


GOOD_ROW = {
    "request_id": "req_1",
    "t": 1.0,
    "prompt_tokens": 20,
    "completion_tokens": 10,
    "ttft_ms": 120.0,
    "model": "m",
}


def good(n: int = 2):
    history = {"data": [dict(GOOD_ROW, request_id=f"r{i}") for i in range(n)]}
    metrics = {"series": {"t": list(range(30)), "active_gb": [2.0] * 30}, "gaps": []}
    stream = {"first_event_before_end": True}
    after = {
        "console_up": True,
        "state_up": False,
        "event_kinds": ["engine_unreachable"],
        "history_rows": n,
    }
    return n, history, metrics, 40.0, stream, after


def test_a_complete_run_passes():
    assert load().evaluate(*good()) == []


def test_each_failure_is_reported_not_swallowed():
    mod = load()
    n, history, metrics, secs, stream, after = good()
    assert any(
        "request log has" in p
        for p in mod.evaluate(5, history, metrics, secs, stream, after)
    )
    bad_row = {
        "data": [dict(GOOD_ROW, completion_tokens=0), dict(GOOD_ROW, ttft_ms=None)]
    }
    out = mod.evaluate(2, bad_row, metrics, secs, stream, after)
    assert any("token counts" in p for p in out) and any("TTFT" in p for p in out)
    leaky = {"data": [dict(GOOD_ROW, messages="x"), dict(GOOD_ROW)]}
    assert any(
        "content" in p for p in mod.evaluate(2, leaky, metrics, secs, stream, after)
    )
    few = {"series": {"t": [1, 2], "active_gb": [2.0, 2.0]}, "gaps": []}
    assert any(
        "metrics history has" in p
        for p in mod.evaluate(n, history, few, secs, stream, after)
    )
    nomem = {"series": {"t": list(range(30)), "active_gb": [None] * 30}, "gaps": []}
    assert any(
        "Metal memory" in p
        for p in mod.evaluate(n, history, nomem, secs, stream, after)
    )
    gappy = dict(metrics, gaps=[[1, 2]])
    assert any(
        "gaps" in p for p in mod.evaluate(n, history, gappy, secs, stream, after)
    )
    assert any(
        "did not stream" in p
        for p in mod.evaluate(
            n, history, metrics, secs, {"first_event_before_end": False}, after
        )
    )
    dead = dict(after, console_up=False)
    assert any(
        "did not survive" in p
        for p in mod.evaluate(n, history, metrics, secs, stream, dead)
    )
    unaware = dict(after, state_up=True, event_kinds=[])
    out = mod.evaluate(n, history, metrics, secs, stream, unaware)
    assert any("did not notice" in p for p in out) and any(
        "engine_unreachable" in p for p in out
    )
    assert any(
        "stopped answering" in p
        for p in mod.evaluate(
            n, history, metrics, secs, stream, dict(after, history_rows=0)
        )
    )


def test_the_script_parses_its_arguments_and_has_help():
    out = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0 and "--console-port" in out.stdout


def test_the_script_never_uses_pkill_and_kills_its_process_group():
    text = SCRIPT.read_text()
    assert (
        "pkill" not in text
        and "killpg(proc.pid" in text
        and "start_new_session=True" in text
    )


def test_stop_tree_survives_an_already_exited_group_and_kills_orphan_children():
    """The cleanup that raised PermissionError after a PASS: the engine already exited, its group
    could no longer be signalled, and the console child was still running."""
    import os
    import time

    mod = load()
    # a leader that exits at once, leaving a child in the same session; the leader prints the
    # child's pid once it exists, so nothing here waits a fixed time for it
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import subprocess,sys,time; k=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']);"
            " print(k.pid, flush=True); time.sleep(0.2)",
        ],
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    child = None
    grandchild = None
    try:
        grandchild = int(proc.stdout.readline())
        kids = mod.descendants(
            proc.pid
        )  # may be empty once the leader is reaped; also covered below
        proc.wait(timeout=5)
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            start_new_session=True,
        )
        mod.stop_tree(proc)  # leader already gone: must return without raising
        for pid in {*kids, grandchild}:
            # the group kill is asynchronous in the kernel: wait for the pid to be gone, bounded
            end = time.monotonic() + 10
            while mod.alive(pid) and time.monotonic() < end:
                time.sleep(0.02)
            assert not mod.alive(pid)

        # a live child in its own group is killed through the pid fallback path
        class Fake:
            pid = child.pid

            def poll(self):
                return child.poll()

            def kill(self):
                child.kill()

            def wait(self, timeout=None):
                return child.wait(timeout=timeout)

        mod.stop_tree(Fake())
        assert child.wait(timeout=10) is not None
        assert not mod.alive(child.pid)
        assert os.getpid() != child.pid
    finally:
        proc.stdout.close()
        for p in (proc, child):
            if p is not None and p.poll() is None:
                p.kill()
            if p is not None:
                p.wait(timeout=10)
        if grandchild is not None and mod.alive(grandchild):
            os.kill(grandchild, 9)


def test_a_pass_exits_zero_even_when_cleanup_meets_a_gone_group(monkeypatch):
    mod = load()

    def boom(pid, sig):
        raise PermissionError

    monkeypatch.setattr(mod.os, "killpg", boom)
    proc = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    proc.wait(timeout=5)
    mod.stop_tree(proc)  # no raise
