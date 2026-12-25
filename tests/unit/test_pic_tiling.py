"""The tiling probe measures a difference of one pixel."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def test_apart(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts" / "research"))
    spec = importlib.util.spec_from_file_location(
        "pic_zimage_tiling", ROOT / "scripts" / "research" / "pic_zimage_tiling.py"
    )
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    a, b = Image.new("RGB", (4, 4), (0, 0, 0)), Image.new("RGB", (4, 4), (30, 0, 0))
    assert probe.apart(a, a) == (0, 0.0) and probe.apart(a, b) == (30, 10.0)
