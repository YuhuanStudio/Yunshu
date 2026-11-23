"""HWV-4: which test file holds the M5 unit-suite memory peak?

A pytest plugin (``-p hwv_mem_plugin``, ``PYTHONPATH=scripts/research``). It runs one shard of the test files
(``HWV_SHARD=k/N``: the k-th of N interleaved slices of the sorted module list) and, per module, resets the MLX peak counter
at the first test and writes one JSON line at the last: peak / active / cache bytes and RSS (``HWV_MEM_OUT``).
``summarize`` prints the files by peak. MLX is imported lazily so the CPU unit test can fake it.
"""

from __future__ import annotations

import json
import os
import resource
import sys
from pathlib import Path
from typing import Any

_STATE: dict[str, Any] = {"module": None, "left": {}, "out": None}


def _mx() -> Any:
    import mlx.core as mx

    return mx


def _rss_bytes() -> int:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == "darwin" else r * 1024)


def shard_of(modules: list[str], spec: str) -> set[str]:
    k, n = (int(x) for x in spec.split("/"))
    if not 0 <= k < n:
        raise ValueError(f"HWV_SHARD {spec!r}: need 0 <= k < n")
    return {m for i, m in enumerate(sorted(set(modules))) if i % n == k}


def pytest_collection_modifyitems(config: Any, items: list[Any]) -> None:
    spec = os.environ.get("HWV_SHARD")
    if spec:
        keep = shard_of([i.module.__name__ for i in items], spec)
        dropped = [i for i in items if i.module.__name__ not in keep]
        items[:] = [i for i in items if i.module.__name__ in keep]
        config.hook.pytest_deselected(items=dropped)
    left: dict[str, int] = {}
    for i in items:
        left[i.module.__name__] = left.get(i.module.__name__, 0) + 1
    _STATE["left"] = left
    _STATE["out"] = os.environ.get("HWV_MEM_OUT")


def pytest_runtest_setup(item: Any) -> None:
    name = item.module.__name__
    if _STATE["module"] != name:
        _STATE["module"] = name
        _mx().reset_peak_memory()


def pytest_runtest_teardown(item: Any) -> None:
    name = item.module.__name__
    _STATE["left"][name] -= 1
    if _STATE["left"][name] > 0 or not _STATE["out"]:
        return
    mx = _mx()
    row = {
        "module": name,
        "peak": int(mx.get_peak_memory()),
        "active": int(mx.get_active_memory()),
        "cache": int(mx.get_cache_memory()),
        "rss_max": _rss_bytes(),
    }
    with open(_STATE["out"], "a") as f:
        f.write(json.dumps(row) + "\n")


def summarize(path: str, top: int = 15) -> list[dict]:
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    rows.sort(key=lambda r: -r["peak"])
    for r in rows[:top]:
        print(
            f"{r['peak'] / 2**30:8.2f} GiB peak  {r['active'] / 2**30:7.2f} active  {r['module']}"
        )
    return rows[:top]


if __name__ == "__main__":
    summarize(sys.argv[1])
