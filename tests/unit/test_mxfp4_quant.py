"""on-the-fly weight quantization at load (YUNSHU_QUANT_MODE)."""

from __future__ import annotations

import mlx.nn as nn

from yunshu_engine.round_driver.textlm import quantize_on_load


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(64, 64, bias=False)  # 64 % 32 == 0 → quantizable


def test_mxfp4_quantizes_linear():
    m = _Tiny()
    assert isinstance(m.fc, nn.Linear) and not isinstance(m.fc, nn.QuantizedLinear)
    quantize_on_load(m, "mxfp4")
    # The Linear should now be a QuantizedLinear with mxfp4 params.
    assert isinstance(m.fc, nn.QuantizedLinear)
    assert m.fc.bits == 4 and m.fc.group_size == 32


def test_affine_defaults():
    m = _Tiny()
    quantize_on_load(m, "affine")
    assert isinstance(m.fc, nn.QuantizedLinear)
    assert m.fc.bits == 4 and m.fc.group_size == 64


def test_already_quantized_is_noop():
    from yunshu_engine import engagement, fallbacks

    m = _Tiny()
    assert quantize_on_load(m, "mxfp4") == 1  # now QuantizedLinear
    # Re-applying must be a safe no-op (QuantizedLinear has no to_quantized): nothing quantized, and it is
    # counted as a fallback, never as an engagement.
    before = engagement.snapshot().get("weight_quant_on_load", {}).get("count", 0)
    noop = fallbacks.counts().get("weight_quant_noop", {}).get("count", 0)
    assert quantize_on_load(m, "affine") == 0
    assert (
        engagement.snapshot().get("weight_quant_on_load", {}).get("count", 0) == before
    )
    assert fallbacks.counts()["weight_quant_noop"]["count"] == noop + 1
    assert isinstance(m.fc, nn.QuantizedLinear)
    assert m.fc.group_size == 32  # unchanged from the mxfp4 pass (not re-quantized)


def test_non_group_aligned_skipped():
    class _Odd(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(48, 48, bias=False)  # 48 % 32 != 0 → skipped for mxfp4

    m = _Odd()
    quantize_on_load(m, "mxfp4")
    assert isinstance(m.fc, nn.Linear) and not isinstance(m.fc, nn.QuantizedLinear)
