"""Spec off on a spec family must run the spec lane's plain-decode arithmetic."""

from types import SimpleNamespace

import pytest

from yunshu_engine import spec_select
from yunshu_engine.engine import Engine
from yunshu_engine.runner_build import (
    apc_prefill_stride,
    build_batch_runner,
    generic_draft_mode,
)


class _StopError(Exception):
    pass


def _build(monkeypatch, model_type, lanes=True):
    calls = []
    monkeypatch.setattr(
        "yunshu_engine.utils.hardware.is_paravirtual_metal", lambda: False
    )
    # a Qwen3.5 target takes the packed driver layer, any other family the generic one
    monkeypatch.setattr(
        Engine, "_round_driver_wanted", lambda *_: model_type == "qwen3_5"
    )
    from yunshu_engine.blocks import linear as lane_linear

    monkeypatch.setattr(
        lane_linear, "convert", lambda lm, skip=(): {"converted": 0, "skipped": []}
    )
    from yunshu_engine.arch.qwen35 import tree_verify

    monkeypatch.setattr(tree_verify, "lane_projections", lambda lm: lanes)
    monkeypatch.setattr(
        spec_select,
        "choose",
        lambda *a, **k: spec_select.SpecChoice("none", None, "off"),
    )
    import yunshu_engine.kernels.batch_invariant as bi
    import yunshu_engine.kernels.omlx as omlx
    import yunshu_engine.kernels.tensorfold.lane_qmm as qmm
    from yunshu_engine.kernels import buffer_cache

    monkeypatch.setattr(omlx, "apply", lambda *a: calls.append("omlx") or {})
    monkeypatch.setattr(bi, "install", lambda *a, **k: calls.append("install") or True)
    monkeypatch.setattr(qmm, "ready", lambda: False)

    def stop(*_a, **_k):
        raise _StopError

    monkeypatch.setattr(buffer_cache, "install", stop)
    monkeypatch.setattr(buffer_cache, "auto_limit_gib", lambda *_: 0)
    eng = object.__new__(Engine)
    eng._config = {"model_type": model_type}
    eng._model = SimpleNamespace(
        language_model=SimpleNamespace(
            args=SimpleNamespace(tie_word_embeddings=False), named_modules=lambda: []
        ),
        named_modules=lambda: [],
    )
    eng._apc_backend = None
    with pytest.raises(_StopError):
        build_batch_runner(eng, "/nonexistent")
    return eng, calls


def test_spec_off_spec_family_installs_invariant(monkeypatch):
    eng, calls = _build(monkeypatch, "qwen3_5")
    assert "install" in calls and "omlx" in calls
    assert eng._prefix_invariant_dispatch is True
    assert eng._apc_prefill_stride > 0


def test_non_spec_family_untouched(monkeypatch):
    eng, calls = _build(monkeypatch, "gemma4")
    # the generic layer: the model's own stock forward, no kernel installs, and the prefill grid
    # as the APC stride (stock prefill is not split-invariant: a hit must run a cold prompt's spans)
    assert calls == []
    assert eng._prefix_invariant_dispatch is False
    assert eng._apc_prefill_stride == 2048


def test_flash_next_apc_uses_the_prefill_grid():
    # Flash-Next prefill is not split-invariant, so an APC hit is exact only where a cold run of
    # the same request also has a forward boundary (grid multiples, semantic boundaries). With
    # stride 0 a turn-2 hit restored at the turn-1 prompt end and logprobs drifted (|dlp| 0.05).
    assert apc_prefill_stride(True, False, True, 2048) == 2048
    assert apc_prefill_stride(True, True, False, 2048) == 2048
    assert apc_prefill_stride(True, False, False, 2048) == 0
    assert apc_prefill_stride(False, False, False, 2048) == 0
    # the generic driver layer (stock forward per row) takes the grid as well
    assert apc_prefill_stride(False, False, False, 2048, generic=True) == 2048


def test_unquantized_qwen35_keeps_the_packed_layer_and_needs_no_lane_self_test(
    monkeypatch,
):
    """An unquantized checkpoint is a packed-layer model: its projections are plain Linear, which the verifier
    runs one token at a time (row-invariant at any window width), so no lane matmul and no self-test."""
    from types import SimpleNamespace

    import mlx.nn as nn

    from yunshu_engine.arch.qwen35 import forward as rd_forward
    from yunshu_engine.kernels.tensorfold import lane_qmm

    monkeypatch.setattr(rd_forward, "unsupported_reason", lambda lm: None)
    monkeypatch.setattr(
        lane_qmm, "ready", lambda: False
    )  # a host without the lane matmul
    dense = SimpleNamespace(named_modules=lambda: [("a", nn.Linear(4, 4))])
    quantized = SimpleNamespace(
        named_modules=lambda: [("a", nn.QuantizedLinear(64, 64, bits=4))]
    )
    from yunshu_engine.arch.qwen35.hooks import Qwen35Hooks

    hooks = Qwen35Hooks()
    assert hooks.wants_round_driver(dense) is True
    assert (
        hooks.wants_round_driver(quantized) is False
    )  # quantized needs the lane matmul


def test_generic_layer_engaged_mode_names_the_row_drafter():
    none = SimpleNamespace(assistant=None, draft_lm=None, head=None)
    assert generic_draft_mode(None, False) is None
    assert generic_draft_mode(None, True) == "ngram"
    assert generic_draft_mode(none, False) is None
    assert (
        generic_draft_mode(
            SimpleNamespace(assistant=None, draft_lm=object(), head=None), True
        )
        == "draftlm"
    )
    assert (
        generic_draft_mode(
            SimpleNamespace(assistant=object(), draft_lm=None, head=None), False
        )
        == "assistant"
    )
    assert (
        generic_draft_mode(
            SimpleNamespace(assistant=None, draft_lm=None, head=object()), False
        )
        == "head"
    )
