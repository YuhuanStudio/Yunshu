"""Qwen4 readiness D1 (2026-11-11): fused-kernel gates that fall back to upstream are counted, not silent.

J-2 step 2: the MoE row cap is gone, the fused experts take any row count, so there is no row-cap fallback left to count.
"""

from types import SimpleNamespace

import pytest

from yunshu_engine import fallbacks
from yunshu_engine.arch.qwen4.kernels import tf_hc_forward
from yunshu_engine.arch.qwen4.kernels.tf_flash_next import experts


@pytest.mark.parametrize("rows", [1, 16, 17, 32, 2048])
def test_the_fused_moe_takes_any_row_count_without_a_fallback(monkeypatch, rows):
    fallbacks.reset()
    monkeypatch.setitem(tf_hc_forward._STATE, "moe", True)
    plan = {"router": "gw", "sw": "sw", "se": "se", "top_k": 10, "experts": 512}
    monkeypatch.setattr(tf_hc_forward, "_moe_plan", lambda mlp: plan)
    monkeypatch.setattr(experts, "router", lambda x, w: "logits")
    monkeypatch.setattr(tf_hc_forward, "_grouped", lambda *a: ("Y", "W", "logits"))
    mlp = SimpleNamespace(switch_mlp=SimpleNamespace())
    got = tf_hc_forward._moe(mlp, SimpleNamespace(shape=(rows, 512)))
    assert got == ("grouped", ("Y", "W", "logits"))
    assert "tf_moe_rows" not in fallbacks.counts()
    fallbacks.reset()


def test_a_disabled_moe_still_returns_none(monkeypatch):
    monkeypatch.setitem(tf_hc_forward._STATE, "moe", False)
    monkeypatch.setattr(tf_hc_forward, "_moe_plan", lambda mlp: {"plan": 1})
    assert tf_hc_forward._moe(object(), SimpleNamespace(shape=(8, 512))) is None
