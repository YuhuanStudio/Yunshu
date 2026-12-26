"""The packed Qwen3.5 layer's attention kernels (tile / ragged) take bf16 only: a checkpoint whose attention
computes in another dtype is served on the generic layer (a counted ``packed_layer_dtype`` fallback) instead of
reaching a Metal kernel that does not compile for it (``const_cast from 'const device float *'``)."""

from __future__ import annotations

import pytest

pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from tests.support.apc_manager_e2e_support import model  # noqa: E402,F401  (bf16 / fp32 tiny hybrid fixture)
from yunshu_engine import engagement, fallbacks  # noqa: E402
from yunshu_engine.arch.qwen35.hooks import Qwen35Hooks  # noqa: E402
from yunshu_engine.blocks.kv import non_bf16_attention  # noqa: E402


def test_packed_layer_wants_bf16_attention_only(model):  # noqa: F811
    import mlx.core as mx

    lm = model.language_model
    dtype = lm.model.layers[3].self_attn.q_proj.weight.dtype
    fallbacks.reset()
    engagement.reset()
    wanted = Qwen35Hooks().wants_round_driver(lm)
    if dtype == mx.bfloat16:
        assert wanted and non_bf16_attention(lm) is None
        assert "packed_layer_dtype" not in fallbacks.counts()
    else:
        assert not wanted and non_bf16_attention(lm) == dtype
        assert fallbacks.counts()["packed_layer_dtype"]["count"] == 1
        assert engagement.snapshot()["packed_layer_dtype_refused"]["count"] == 1


def test_failed_lane_selftest_is_a_counted_layer_switch(monkeypatch):
    import mlx.nn as nn

    from yunshu_engine.arch.qwen35 import forward
    from yunshu_engine.kernels.tensorfold import lane_qmm

    class _Lm:
        def named_modules(self):
            return [("q", nn.QuantizedLinear(64, 64, bits=4, group_size=64))]

    monkeypatch.setattr(forward, "unsupported_reason", lambda lm: None)
    monkeypatch.setattr("yunshu_engine.blocks.kv.non_bf16_attention", lambda lm: None)
    monkeypatch.setattr(lane_qmm, "ready", lambda: False)
    fallbacks.reset()
    engagement.reset()
    assert not Qwen35Hooks().wants_round_driver(_Lm())
    assert fallbacks.counts()["lane_selftest_failed"]["count"] == 1

    assert engagement.snapshot()["lane_selftest_refused"]["count"] == 1
