"""CPU test of the bracket timers of scripts/research/host_split_plain.py."""

import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "host_split_plain",
    Path(__file__).resolve().parents[2] / "scripts/research/host_split_plain.py",
)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_timed_counts_only_when_gated():
    seg = mod.Seg()
    on = {"v": False}
    fn = mod.timed(seg, lambda x: x + 1, lambda: on["v"])
    assert fn(1) == 2 and seg.calls == 0
    on["v"] = True
    assert fn(2) == 3 and seg.calls == 1
    assert mod.summarize({"a": seg}, 1)["a"]["calls"] == 1.0
