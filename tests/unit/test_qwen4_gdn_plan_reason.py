"""A Flash-Next GDN verify that misses its plan says why: the counter detail names row_ok and plan."""

from types import SimpleNamespace

from yunshu_engine import fallbacks
from yunshu_engine.arch.qwen35.kernels.omlx_q4 import qwen35_gdn_prework as prework
from yunshu_engine.arch.qwen4.kernels import qwen4_gdn


def test_missing_plan_is_named_in_the_counter(monkeypatch):
    fallbacks.reset()
    monkeypatch.setattr(qwen4_gdn, "_row_ok", lambda *a: True)
    monkeypatch.setattr(qwen4_gdn, "plan_for", lambda layer: None)
    inputs = SimpleNamespace(ndim=3, shape=(1, 2, 2560))
    out = qwen4_gdn.gated_delta(
        SimpleNamespace(), object(), inputs, None, object(), lambda *a: "composed"
    )
    assert out == "composed"
    detail = fallbacks.counts()["qwen4_gdn_verify"]["first"]
    assert "row_ok=True" in detail and "plan=none" in detail
    fallbacks.reset()
    assert prework  # the module the gate imports
