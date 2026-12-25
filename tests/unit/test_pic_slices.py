"""The slice probe reports the longest slice."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_longest(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts" / "research"))
    spec = importlib.util.spec_from_file_location(
        "pic_zimage_slices", ROOT / "scripts" / "research" / "pic_zimage_slices.py"
    )
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    slices = [("encoded", 5.0), ("blocks", 40.0), ("0", 7.0)]
    assert probe.longest(slices) == 40.0 and probe.longest(slices, ("0",)) == 7.0
