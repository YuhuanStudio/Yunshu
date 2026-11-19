"""CPU checks of the linear row-invariance script's helpers (the GPU run is a separate job)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_PATH = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "research"
    / "linear_rows_check.py"
)
_spec = importlib.util.spec_from_file_location("linear_rows_check", _PATH)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


class _Dense:
    def __init__(self, out, inn):
        self.weight = np.zeros((out, inn))

    def __call__(self, x):
        return x


class _Quant:
    def __init__(self, out, groups, group_size):
        self.weight = np.zeros((out, groups))
        self.scales = np.zeros((out, groups))
        self.group_size = group_size
        self.bits = 4

    def __call__(self, x):
        return x


class _Layer:
    def __init__(self, mods):
        self._mods = mods

    def named_modules(self):
        return list(self._mods)


def test_inputs_are_a_stable_prefix() -> None:
    assert np.array_equal(mod.make_inputs(4, 8), mod.make_inputs(16, 8)[:4])


def test_linears_reports_input_widths_of_dense_and_quantized_modules() -> None:
    layer = _Layer(
        [
            ("q_proj", _Quant(16, 4, 64)),
            ("o_proj", _Dense(8, 32)),
            ("input_layernorm", _Dense(8, 8)),
            ("embed", _Dense(8, 8)),
            ("act", SimpleNamespace()),
        ]
    )
    got = {name: dim for name, _, dim in mod.linears(layer)}
    assert got == {"q_proj": 256, "o_proj": 32}


class _Lane:
    def __init__(self, inn):
        self.weight = np.zeros((4, 4))  # tiled: the width is not in its shape
        self.input_dims = inn

    def __call__(self, x):
        return x


def test_a_lane_linear_reports_its_input_dims() -> None:
    layer = _Layer([("in_proj_qkv", _Lane(2560))])
    assert [(n, d) for n, _, d in mod.linears(layer)] == [("in_proj_qkv", 2560)]
