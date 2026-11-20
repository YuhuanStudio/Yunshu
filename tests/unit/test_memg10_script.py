"""The G-10 research script's pure parts (no server, no GPU)."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

R = Path(__file__).resolve().parents[2] / "scripts" / "research"


def load(name):
    spec = importlib.util.spec_from_file_location(name, R / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def test_pick_and_flatten():
    m = load("memg10")
    flat = m.flatten(
        {
            "mlx": {
                "active_bytes": 5,
                "cache_bytes": 7,
                "peak_bytes": 9,
                "active_gb": 1.0,
            },
            "process": {"footprint_bytes": 11, "footprint_peak_bytes": 13},
        }
    )
    assert m.pick(flat) == {"active": 5, "cache": 7, "peak": 9, "footprint": 11}


def test_summarize_one_row_per_mark():
    m = load("memg10")
    s = [
        {"tokens": t, "active": 2**20 * t, "cache": 0, "peak": 0}
        for t in (0, 100, 256, 300, 600)
    ]
    rows = m.summarize(s)
    assert [r["tokens"] for r in rows] == [0, 256, 512]


def test_step_wrapper_clears_every_n_tokens():
    s = load("memg10_serve")
    cleared = []
    c = {"tokens": 0, "last": 0, "clears": 0}
    step = lambda self: [SimpleNamespace(token=1), SimpleNamespace(token=None)]  # noqa: E731
    w = s.wrap_step(step, lambda: cleared.append(1), lambda: 3, c)
    for _ in range(7):
        w(None)
    assert c["tokens"] == 7 and len(cleared) == 2
    off = s.wrap_step(
        step,
        lambda: cleared.append(1),
        lambda: 0,
        {"tokens": 0, "last": 0, "clears": 0},
    )
    for _ in range(7):
        off(None)
    assert len(cleared) == 2
