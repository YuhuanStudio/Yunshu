"""Measured context gates retain original input identity only where enabled."""

import math
from types import SimpleNamespace

import pytest

from tests.support.arming_util import arm  # noqa: E402
from yunshu_engine.kernels import arming  # noqa: E402

mx = pytest.importorskip("mlx.core")
from yunshu_engine.blocks import linear as ll  # noqa: E402


class Array:
    def __init__(self, shape, dtype):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.size = math.prod(shape)

    def reshape(self, *shape):
        shape = list(shape)
        if -1 in shape:
            shape[shape.index(-1)] = self.size // math.prod(n for n in shape if n != -1)
        return Array(shape, self.dtype)

    def astype(self, dtype):
        return Array(self.shape, dtype)


class Projection(SimpleNamespace):
    def __contains__(self, key):
        return False

    # a Module's arrays are dict items (LaneLinear._rows reads them by item)
    def __getitem__(self, key):
        return getattr(self, key)

    nt = ll.LaneLinear.nt  # the class defaults a real module inherits
    sk = ll.LaneLinear.sk
    _one = ll.LaneLinear._one
    _rows = ll.LaneLinear._rows


@pytest.mark.parametrize(
    "rows,dtype,enabled,original",
    [
        (16, mx.bfloat16, True, True),
        (16, mx.bfloat16, False, False),
        (16, mx.float32, True, False),
        (512, mx.bfloat16, True, False),
    ],
)
def test_original_bf_identity_reaches_the_matmul_boundary(
    monkeypatch, rows, dtype, enabled, original
):
    calls = []

    def matmul(x, *_, **__):
        calls.append(x)
        return Array((*x.shape[:-1], 32), mx.bfloat16)

    monkeypatch.setattr(ll.lane_qmm, "lane_matmul", matmul)
    arm(monkeypatch, stock_rows=0)
    arm(monkeypatch, sum_reuse=enabled)
    projection = Projection(
        input_dims=64,
        output_dims=32,
        group_size=64,
        bits=4,
        tiled=True,
        weight=None,
        sbt=None,
    )
    x = Array((1, rows, 64), dtype)
    y = ll.LaneLinear.__call__(projection, x)
    assert (calls[0] is x) == original
    assert calls[0].dtype == mx.bfloat16
    assert y.shape == (1, rows, 32) and y.dtype == dtype


def test_disabling_the_policy_clears_reuse(monkeypatch):
    arm(monkeypatch, sum_policy=True, sum_reuse=True)
    arming.configure_sum_policy(False)
    assert not arming.sum_reuse()


def test_copy_graft_retains_long_context_sum_policy(monkeypatch):
    """Run the real DFlash serving configuration (``SpecInstall.configure_dflash_serving``) with a stubbed target."""
    from yunshu_engine.arch.qwen35 import dflash_fast, spec_install
    from yunshu_engine.arch.qwen35.spec_install import SpecInstall

    monkeypatch.setattr(dflash_fast, "supported", lambda *_: True)
    monkeypatch.setattr(dflash_fast, "prepare", lambda *_: None)
    monkeypatch.setattr(dflash_fast, "warm_verify", lambda *_: 0)
    calls = []
    monkeypatch.setattr(arming, "configure_sum_policy", calls.append)
    for rows in (16, 32):
        monkeypatch.setattr(
            spec_install, "configure_copy", lambda *a, _r=rows, **k: (_r, True)
        )
        kernels = {"invariant": True}
        SpecInstall().configure_dflash_serving(None, None, kernels)
        assert kernels.get("lane_sum_identity") == "long-context"
    assert calls == [True, True]
