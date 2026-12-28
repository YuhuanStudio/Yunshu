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

from yunshu_engine import module_cache  # noqa: E402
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


@pytest.fixture(autouse=True)
def _same_cache_identity(monkeypatch):
    """Force an identity collision without depending on CPython's allocator.

    Cover both the old forward's id-keyed table and the current owner stamp.
    Other Python users of id(), including pytest, keep their real identities.
    """
    for module in (tf_hc_forward, module_cache):
        monkeypatch.setattr(module, "id", lambda obj: 1234, raising=False)


def test_a_later_module_at_the_same_address_is_not_served_the_old_plan():
    old = _HyperConnection(quantized=True)
    assert tf_hc_forward._plan(old) is not None
    del old
    gc.collect()
    new = _HyperConnection(quantized=False)
    assert tf_hc_forward._plan(new) is None


def test_a_verdict_of_a_dropped_module_is_not_given_to_the_next():
    old = _HyperConnection(quantized=False)
    assert tf_hc_forward._plan(old) is None
    del old
    gc.collect()
    new = _HyperConnection(quantized=True)
    assert tf_hc_forward._plan(new) is not None
