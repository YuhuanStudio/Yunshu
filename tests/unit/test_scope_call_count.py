"""CPU test of the call counter used by scripts/research/scope_call_count.py (no MLX)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

SPEC = importlib.util.spec_from_file_location(
    "scope_call_count",
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "research"
    / "scope_call_count.py",
)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_counter_counts_by_function_and_key_and_restores():
    fake = SimpleNamespace(flag=lambda key, d, u: u, lookup=lambda key: None)
    original = fake.flag
    counter = mod.Counter()
    counter.wrap(fake, ("flag", "lookup"))
    assert fake.flag("a", 1, 2) == 2
    fake.flag("a", 1, 2)
    fake.flag("b", 1, 2)
    fake.lookup("split")
    assert counter.calls[("flag", "a")] == 2
    assert counter.calls[("flag", "b")] == 1
    assert counter.calls[("lookup", "split")] == 1
    assert counter.total() == 4
    counter.restore()
    assert fake.flag is original
