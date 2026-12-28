"""Resource evidence names the executing node, and each process writes its own file."""

import json
import os
import sys
from types import SimpleNamespace

from scripts.dev import pytest_resources as resources


def test_memory_evidence_reads_existing_runtime_without_importing_it(monkeypatch):
    monkeypatch.setattr(
        resources.resource, "getrusage", lambda who: SimpleNamespace(ru_maxrss=123)
    )
    monkeypatch.setattr(resources.sys, "platform", "darwin")
    monkeypatch.setitem(
        sys.modules,
        "mlx.core",
        SimpleNamespace(
            get_active_memory=lambda: 10,
            get_cache_memory=lambda: 20,
            get_peak_memory=lambda: 40,
        ),
    )
    assert resources.memory_record("a::b") == {
        "kind": "memory",
        "nodeid": "a::b",
        "resident_peak_bytes": 123,
        "mlx_active_bytes": 10,
        "mlx_cache_bytes": 20,
        "mlx_peak_bytes": 40,
    }


def test_high_water_and_skip_evidence_are_saved_once_per_worker(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTEST_RESOURCE_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw2")
    monkeypatch.setattr(resources, "_HIGH_WATER", 0)
    monkeypatch.setattr(resources, "_LAST_MLX_PEAK", 0)
    peak = iter([100, 80, 200])
    monkeypatch.setattr(
        resources,
        "memory_record",
        lambda node: {
            "kind": "memory",
            "nodeid": node,
            "resident_peak_bytes": next(peak),
        },
    )
    for node in ("first", "lower", "higher"):
        resources._memory(node)
    report = SimpleNamespace(
        skipped=True, nodeid="not-here", when="setup", longrepr="requires a checkpoint"
    )
    resources.pytest_runtest_logreport(report)
    file = tmp_path / f"gw2-{os.getpid()}.jsonl"
    records = [json.loads(line) for line in file.read_text().splitlines()]
    assert [r["nodeid"] for r in records] == ["first", "higher", "not-here"]
    assert records[-1]["reason"] == "requires a checkpoint"
    monkeypatch.delenv("PYTEST_XDIST_WORKER")
    report.worker_id = "gw2"
    received = []
    monkeypatch.setattr(resources, "_memory", received.append)
    resources.pytest_runtest_logreport(report)
    assert received == ["not-here"]
    assert not (tmp_path / f"main-{os.getpid()}.jsonl").exists()


def test_metal_peak_growth_is_attributed_even_when_rss_does_not_grow(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("PYTEST_RESOURCE_LOG_DIR", str(tmp_path))
    monkeypatch.setattr(resources, "_HIGH_WATER", 100)
    monkeypatch.setattr(resources, "_LAST_MLX_PEAK", 10)
    monkeypatch.setattr(
        resources,
        "memory_record",
        lambda node: {
            "kind": "memory",
            "nodeid": node,
            "resident_peak_bytes": 100,
            "mlx_peak_bytes": 20,
        },
    )
    resources._memory("metal-growth")
    record = json.loads(next(tmp_path.glob("*.jsonl")).read_text())
    assert record["nodeid"] == "metal-growth" and record["mlx_peak_bytes"] == 20
