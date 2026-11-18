"""K-1 step 1: a Flash-Next prompt span takes the fused-HC / fused-MoE prefill loop when the pack allows it."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx_vlm")
import mlx.core as mx  # noqa: E402

from yunshu_engine import fallbacks  # noqa: E402
from yunshu_engine.arch.qwen4 import flashnext  # noqa: E402
from yunshu_engine.arch.qwen4.kernels import tf_hc_forward  # noqa: E402


def _seg(n=5, embeds=False, positions=False):
    return SimpleNamespace(
        tokens=mx.arange(n, dtype=mx.int32),
        embeds=mx.zeros((n, 4)) if embeds else None,
        position_ids=mx.zeros((3, n), dtype=mx.int64) if positions else None,
        cache=["cache"],
    )


def _spy(monkeypatch, ready: bool):
    calls: dict = {}

    def fake_span(lm, inputs, cache, **kw):
        calls["span"] = (tuple(inputs.shape), cache, kw)
        n = inputs.shape[1]
        feats = [mx.zeros((1, n, 4)) for _ in kw.get("capture_ids", ())]
        return mx.zeros((1, n, 8)), feats

    def fake_upstream(lm, seg, inputs, media, capture_ids, captured):
        calls["upstream"] = (media, tuple(capture_ids), captured is not None)
        return mx.zeros((inputs.shape[1], 8))

    monkeypatch.setattr(tf_hc_forward, "fused_prefill_ready", lambda lm: ready)
    monkeypatch.setattr(flashnext, "span_forward", fake_span)
    monkeypatch.setattr(flashnext, "_upstream_prefill", fake_upstream)
    return calls


def test_a_ready_pack_prefills_through_span_forward(monkeypatch) -> None:
    calls = _spy(monkeypatch, True)
    out = flashnext.prefill(object(), _seg(5))
    assert out.shape == (5, 8)
    assert "upstream" not in calls and calls["span"][0] == (1, 5)
    assert calls["span"][2] == {"capture_ids": ()}


def test_capture_and_media_spans_pass_their_inputs_to_span_forward(monkeypatch) -> None:
    calls = _spy(monkeypatch, True)
    captured: list = []
    flashnext.prefill(
        object(),
        _seg(6, embeds=True, positions=True),
        capture_ids=(1, 3),
        captured=captured,
    )
    kw = calls["span"][2]
    assert kw["capture_ids"] == [1, 3]
    assert kw["inputs_embeds"].shape == (1, 6, 4) and kw["position_ids"].shape == (
        3,
        1,
        6,
    )
    assert len(captured) == 2 and captured[0].shape == (6, 4)


def test_capture_ids_without_a_sink_capture_nothing(monkeypatch) -> None:
    calls = _spy(monkeypatch, True)
    flashnext.prefill(object(), _seg(4), capture_ids=(1,), captured=None)
    assert calls["span"][2]["capture_ids"] == ()


def test_a_pack_the_fused_loop_cannot_take_prefills_on_the_upstream_layers(
    monkeypatch,
) -> None:
    calls = _spy(monkeypatch, False)
    flashnext.prefill(object(), _seg(4, embeds=True))
    assert "span" not in calls and "upstream" in calls
    assert "inputs_embeds" in calls["upstream"][0]


def test_the_readiness_check_counts_the_upstream_prefill(monkeypatch) -> None:
    fallbacks.reset()
    monkeypatch.setitem(tf_hc_forward._STATE, "installed", False)
    lm = SimpleNamespace(model=SimpleNamespace(layers=[1, 2]))
    assert tf_hc_forward.fused_prefill_ready(lm) is False
    assert fallbacks.counts()["tf_hc_forward_model"]["count"] == 1
    fallbacks.reset()


def test_the_prefill_loop_keeps_the_gdn_chunk_at_64_rows() -> None:
    assert tf_hc_forward.GDN_CHUNK == 64
    assert "prefill" in inspect.signature(tf_hc_forward._tf_model).parameters
