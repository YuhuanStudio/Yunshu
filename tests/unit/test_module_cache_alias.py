"""A kernel plan belongs to the module it was built from: a later module at the same address gets its own.

Seen 12-23: in a full suite a plain Linear was served the plan of a dropped quantized one and ``tf_hc_forward`` read
``.bits`` on it. In a server this is wrong weights or a crash after a model reload or a failed load.
"""

from __future__ import annotations

import gc

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
pytest.importorskip("mlx_vlm")

from yunshu_engine.arch.qwen4.kernels import tf_hc_forward  # noqa: E402

WIDTH = 64


class _HyperConnection(nn.Module):
    """The parts ``_plan`` reads; ``quantized`` picks the layout the fused kernels take."""

    def __init__(self, quantized: bool):
        super().__init__()
        self.input_mix_weight_down = nn.Linear(WIDTH, WIDTH, bias=False)
        self.input_mix_weight_up = nn.Linear(WIDTH, WIDTH, bias=False)
        if quantized:
            nn.quantize(self, group_size=64, bits=4)
        self.hc_norm = nn.RMSNorm(WIDTH)
        self.hc_count = 2


def _at_address(address: int, cls):
    """An uninitialised ``cls`` object at ``address`` (freed just before), keeping the misses alive meanwhile."""
    misses = []
    for _ in range(100_000):
        obj = cls.__new__(cls)
        if id(obj) == address:
            return obj
        misses.append(obj)
    raise AssertionError("the freed address was not reused")


def test_a_later_module_at_the_same_address_is_not_served_the_old_plan():
    old = _HyperConnection(quantized=True)
    assert tf_hc_forward._plan(old) is not None
    address = id(old)
    del old
    gc.collect()
    new = _at_address(address, _HyperConnection)
    new.__init__(quantized=False)  # a plain Linear: the fused kernels cannot take it
    assert tf_hc_forward._plan(new) is None


def test_a_verdict_of_a_dropped_module_is_not_given_to_the_next():
    old = _HyperConnection(quantized=False)
    assert tf_hc_forward._plan(old) is None
    address = id(old)
    del old
    gc.collect()
    new = _at_address(address, _HyperConnection)
    new.__init__(quantized=True)
    assert tf_hc_forward._plan(new) is not None
