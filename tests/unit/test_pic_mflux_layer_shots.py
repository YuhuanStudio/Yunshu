"""The script's slice timing keeps every slice and the value."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "pic_mflux_layer_shots", ROOT / "scripts" / "research" / "pic_mflux_layer_shots.py"
)
shots = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(shots)


def test_every_slice_is_timed():
    def gen():
        yield "encoded"
        yield 0
        return "picture"

    value, slices = shots.run_slices(gen())
    assert value == "picture"
    assert [name for name, _ in slices] == ["encoded", "0", "last"]
    assert shots.hole(64).getpixel((48, 48)) == 255 and shots.lines(64).getbbox()
