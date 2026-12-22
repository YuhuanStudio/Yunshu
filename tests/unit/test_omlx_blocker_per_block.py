"""The decline detail names the refused block's own reason, not the last block's (Flash-Next logged 'top_k or no switch_mlp' for blocks
refused on 2-bit experts, because plans are cached and ``_LAST_BLOCKER`` was whatever another block set last)."""

import pytest

pytest.importorskip("mlx.core")

from yunshu_engine.arch.qwen4.kernels import omlx_decode as od  # noqa: E402


class Fake(dict):
    def __init__(self, top_k, switch=None):
        super().__init__()
        self.training = False
        self.top_k = top_k
        if switch is not None:
            self["switch_mlp"] = switch


def test_each_block_keeps_its_own_refusal_reason():
    a, b = Fake(12, {}), Fake(7, {})
    assert od._build_plan(a) is None
    assert od._build_plan(b) is None  # the last refusal is b's
    assert "top_k=12" in od.blocker_of(a)
    assert "top_k=7" in od.blocker_of(b)


def test_the_three_layout_conditions_have_three_reasons():
    training = Fake(8, {})
    training.training = True
    assert od._build_plan(training) is None
    assert "training mode" in od.blocker_of(training)
    missing = Fake(8)
    assert od._build_plan(missing) is None
    assert "no switch_mlp" in od.blocker_of(missing)
    odd = Fake(7, {})
    assert od._build_plan(odd) is None
    assert "top_k=7" in od.blocker_of(odd)
