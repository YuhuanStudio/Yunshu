"""SPEC-34 probe: TaskTrace records closures of an executor."""

from __future__ import annotations

import importlib.util
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "s34_trace", Path(__file__).parents[2] / "scripts/research/s34_trace.py"
)
m = importlib.util.module_from_spec(spec)
sys.modules["s34_trace"] = m
spec.loader.exec_module(m)


def test_trace_records_and_restores():
    ex = ThreadPoolExecutor(max_workers=1)

    def slow():
        time.sleep(0.02)
        return 7

    tr = m.TaskTrace(ex)
    assert ex.submit(slow).result() == 7
    tr.stop()
    assert "submit" not in ex.__dict__
    s = tr.summary()
    assert s["tasks"] == 1
    assert s["worst_ms"] >= 15
    assert "slow" in next(iter(s["by_task"]))
    ex.shutdown()
