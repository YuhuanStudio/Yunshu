"""CPU checks of the tile sweep script's helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "research" / "nax_raw_sweep.py"
)
_spec = importlib.util.spec_from_file_location("nax_raw_sweep", _PATH)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_shapes_parse_as_n_k_bits_group() -> None:
    assert mod.parse_shapes("320,10240,8,64;640,2560,8,128") == [
        (320, 10240, 8, 64),
        (640, 2560, 8, 128),
    ]


def test_a_tile_needs_whole_fragments_per_simdgroup() -> None:
    assert mod.tile_ok((64, 64, 2, 2))
    assert mod.tile_ok((128, 128, 2, 2))
    assert not mod.tile_ok((32, 64, 4, 1))  # 32 / 4 = 8 rows per simdgroup
    assert not mod.tile_ok((64, 24, 2, 2))
