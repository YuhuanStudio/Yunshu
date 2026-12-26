"""The same gate serves eligibility and load-time explanations; no Metal kernels run."""

import pytest

from yunshu_engine import engagement, fallbacks
from yunshu_engine.blocks import linear

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")


def projection(n=64, k=64, bits=4, group=32, dtype=None):
    layer = nn.Linear(k, n, bias=False)
    layer.set_dtype(dtype or mx.bfloat16)
    return nn.QuantizedLinear.from_linear(layer, bits=bits, group_size=group)


@pytest.mark.parametrize(
    "bits,group", [(2, 32), (3, 32), (4, 32), (4, 64), (4, 128), (8, 32)]
)
def test_admission_and_reason_agree(bits, group, monkeypatch):
    monkeypatch.setattr(linear.lane_qmm, "ready", lambda: True)
    layer = projection(k=128, bits=bits, group=group)
    reason = linear.unsupported_reason(layer)
    assert linear.eligible(layer) == (reason is None)
    if not linear.lane_qmm.readable(bits, 64 if group == 128 else group):
        assert f"bits={bits}" in reason and f"group_size={group}" in reason


def test_reason_names_each_rejected_property(monkeypatch):
    monkeypatch.setattr(linear.lane_qmm, "ready", lambda: True)
    assert "class=Linear" in linear.unsupported_reason(nn.Linear(64, 64))
    assert "dtype=" in linear.unsupported_reason(projection(dtype=mx.float32))
    assert "K=32" in linear.unsupported_reason(projection(k=32, group=32))
    assert "N=30" in linear.unsupported_reason(projection(n=30, group=64))
    layer = projection()
    layer.mode = "mxfp8"
    assert "mode=mxfp8" in linear.unsupported_reason(layer)
    layer.mode = "affine"
    del layer["biases"]
    assert "biases absent" in linear.unsupported_reason(layer)
    layer = projection()
    monkeypatch.setattr(linear.lane_qmm, "slice_offset_ok", lambda *a, **k: False)
    assert "slice offset" in linear.unsupported_reason(layer)
    monkeypatch.setattr(linear.lane_qmm, "ready", lambda: False)
    assert "device/ABI" in linear.unsupported_reason(layer)


def test_conversion_logs_and_counts_real_refusal(caplog, monkeypatch):
    monkeypatch.setattr(linear.lane_qmm, "ready", lambda: False)
    model = nn.Module()
    model.projection = projection(group=64)
    engagement.reset()
    fallbacks.reset()
    result = linear.convert(model)
    assert result["converted"] == 0 and len(result["skipped"]) == 1
    assert "device/ABI" in caplog.text
    assert fallbacks.counts()["lane_projection_refused"]["count"] == 1
    assert engagement.snapshot()["lane_projection_refused"]["count"] == 1
