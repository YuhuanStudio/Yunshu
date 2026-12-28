"""Opt-in ci-local evidence: resident high-water marks and skipped node ids.

PYTEST_RESOURCE_LOG_DIR holds one JSONL per process (xdist controllers and
workers never share a file). RSS is a process high-water mark, not an allocation
measurement: the first test to raise it is attribution, not proof of ownership.
No MLX import or allocator settings change is needed to collect the evidence.
"""

from __future__ import annotations

import json
import os
import resource
import sys
from pathlib import Path

import pytest

_HIGH_WATER = 0
_LAST_MLX_PEAK = 0


def _write(record: dict) -> None:
    root = os.environ.get("PYTEST_RESOURCE_LOG_DIR")
    if not root:
        return
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    path = Path(root) / f"{worker}-{os.getpid()}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as out:
        out.write(json.dumps({"pid": os.getpid(), "worker": worker, **record}) + "\n")


def memory_record(nodeid: str) -> dict:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    record = {
        "kind": "memory",
        "nodeid": nodeid,
        "resident_peak_bytes": int(rss * (1 if sys.platform == "darwin" else 1024)),
    }
    mx = sys.modules.get("mlx.core")
    if mx is not None:
        for key, name in (
            ("mlx_active_bytes", "get_active_memory"),
            ("mlx_cache_bytes", "get_cache_memory"),
            ("mlx_peak_bytes", "get_peak_memory"),
        ):
            read = getattr(mx, name, None)
            if callable(read):
                record[key] = int(read())
    return record


def _memory(nodeid: str) -> None:
    if not os.environ.get("PYTEST_RESOURCE_LOG_DIR"):
        return
    global _HIGH_WATER, _LAST_MLX_PEAK
    record = memory_record(nodeid)
    peak = record["resident_peak_bytes"]
    mlx_peak = record.get("mlx_peak_bytes", 0)
    # Metal buffers need not raise RSS. Keep their peak transitions (including
    # a test resetting MLX's counter), as well as the resident high-water marks.
    if peak > _HIGH_WATER or mlx_peak != _LAST_MLX_PEAK:
        _write(record)
        _HIGH_WATER = max(_HIGH_WATER, peak)
        _LAST_MLX_PEAK = mlx_peak


def pytest_collection_finish(session):
    _memory("<collection>")


def pytest_sessionfinish(session, exitstatus):
    _memory("<session>")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    try:
        return (yield)
    finally:
        _memory(item.nodeid)


def pytest_runtest_logreport(report):
    # Reports from workers are also replayed on the controller. Keep the
    # worker's skip evidence once. Attribute controller RSS growth to the
    # report it received, so retained capture/report data is visible too.
    if getattr(report, "worker_id", None) and not os.environ.get("PYTEST_XDIST_WORKER"):
        _memory(report.nodeid)
        return
    if report.skipped:
        _write(
            {
                "kind": "skip",
                "nodeid": report.nodeid,
                "phase": report.when,
                "reason": str(report.longrepr),
            }
        )
