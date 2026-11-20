"""Pytest plugin: the MLX peak and active memory of every test (HWV-4: whole tests/unit peaked 74 GB on the M5, the test that holds it unknown).

Use inside a gpuq job: ``python -m pytest tests/unit -p pytest_mxpeak`` with ``PYTHONPATH=scripts/research`` and ``MXPEAK_OUT=<file.jsonl>``.
One line per test: nodeid, peak_gib (since the previous test), active_gib (after it), cache_gib. The peak is reset after every test, so a
line names the test that raised it. ``top(path, n)`` ranks a finished file."""

from __future__ import annotations

import contextlib
import json
import os

GIB = 2**30


_MX: list = []


def _mx():
    """The real MLX core module, imported once before any test: a test can leave a stub in ``sys.modules`` and every later teardown
    then died with "no attribute get_peak_memory" (the first M5 unit-peak run: 36711 errors)."""
    if not _MX:
        try:
            import mlx.core as mx
        except ImportError:  # a CPU-only interpreter: the plugin records nothing
            mx = None
        _MX.append(mx)
    return _MX[0]


def pytest_configure(config):  # noqa: ARG001
    _mx()


def _row(mx, nodeid: str) -> dict:
    return {
        "nodeid": nodeid,
        "peak_gib": round(mx.get_peak_memory() / GIB, 3),
        "active_gib": round(mx.get_active_memory() / GIB, 3),
        "cache_gib": round(mx.get_cache_memory() / GIB, 3),
    }


def pytest_runtest_teardown(item, nextitem):  # noqa: ARG001
    out = os.environ.get("MXPEAK_OUT")
    mx = _mx()
    if not out or mx is None:
        return
    try:
        row = _row(mx, item.nodeid)
    except Exception as exc:  # noqa: BLE001 - a measuring plugin never fails a test
        row = {"nodeid": item.nodeid, "error": f"{type(exc).__name__}: {exc}"}
    with open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    with contextlib.suppress(Exception):
        mx.reset_peak_memory()


def top(path: str, n: int = 15) -> list[dict]:
    """The ``n`` tests with the highest peak, and a flag when the active memory kept growing from the test before (a leak)."""
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    prev = 0.0
    for r in rows:
        r["active_growth_gib"] = round(r["active_gib"] - prev, 3)
        prev = r["active_gib"]
    return sorted(rows, key=lambda r: r["peak_gib"], reverse=True)[:n]
