from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from tests.support.timing import wall_clock
from yunshu_verify import executors, runner  # noqa: E402
from yunshu_verify.executors import Ctx, Outcome, _heartbeat  # noqa: E402


@wall_clock
def test_a_long_request_prints_progress_while_it_waits(tmp_path):
    """A streamed 128K prefill answers nothing for ~18 minutes; gpuq stops a job whose log is silent for STALL_MIN. The
    waiting side prints a line every interval, with the server log's growth, so a slow request is not read as a hang."""
    log = tmp_path / "server.log"
    log.write_text("")
    ctx = Ctx(vars={"server_log": str(log)})
    lines: list[str] = []
    with _heartbeat.heartbeat(ctx, "memory_long", every_s=0.05, out=lines.append):
        with log.open("a") as f:
            f.write(
                "INFO streamed prefill step: 8 spans, 16384 tokens\nINFO layer-major prefill: 8 spans, 42 layer stacks read once\n"
            )
        time.sleep(0.3)
    assert len(lines) >= 3, lines
    assert all(x.startswith("[verify] memory_long: running") for x in lines)
    assert "2 prefill lines" in lines[-1] and "server log +" in lines[-1]
    n = len(lines)
    time.sleep(0.2)
    assert len(lines) == n  # stopped with the request
    assert not [t for t in threading.enumerate() if t.name == "verify-heartbeat"]
    assert (
        _heartbeat.HEARTBEAT_S * 10 < 15 * 60
    )  # many beats inside the queue's stall window


def test_every_cell_runs_under_the_heartbeat(monkeypatch):
    """The mechanism lives in run_cell, not in any one executor: a slow cell of any kind speaks."""
    lines: list[str] = []
    real = _heartbeat.heartbeat
    monkeypatch.setattr(
        runner,
        "heartbeat",
        lambda ctx, label: real(ctx, label, every_s=0.05, out=lines.append),
    )
    executors._load()
    monkeypatch.setitem(
        executors._RUN, "slowprobe", lambda c, x: (time.sleep(0.25), Outcome())[1]
    )
    cell = SimpleNamespace(id="slow_cell", kind="slowprobe", est_s=1)
    out, _ = runner.run_cell(cell, Ctx())
    assert out.status == "PASS", out.reasons
    assert len(lines) >= 2 and all("slow_cell" in x for x in lines)
