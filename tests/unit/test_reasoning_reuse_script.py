"""The cache-reuse measurement passes only when the restored turn reused more than the control."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def test_the_verdict_and_the_unique_prefix():
    path = Path(__file__).resolve().parents[2] / "scripts/research/reasoning_reuse.py"
    spec = importlib.util.spec_from_file_location("reasoning_reuse", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.verdict((200, 900, 1000), (200, 700, 1000))
    assert not mod.verdict((200, 700, 1000), (200, 700, 1000))
    assert not mod.verdict((0, 900, 1000), (0, 700, 1000))  # it never thought
    assert mod.system("a") != mod.system("b")
