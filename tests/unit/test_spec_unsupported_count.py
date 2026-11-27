"""A spec-family model the round driver refuses decodes plain on the generic layer and is counted."""

from types import SimpleNamespace

import pytest

from yunshu_engine import fallbacks, spec_select
from yunshu_engine.engine import Engine
from yunshu_engine.runner_build import build_batch_runner


class _StopError(Exception):
    pass


def _build_refused(monkeypatch, model_type):
    monkeypatch.setattr(
        "yunshu_engine.utils.hardware.is_paravirtual_metal", lambda: False
    )
    # the registry says this model_type is a spec family, but the round driver refuses it
    monkeypatch.setattr(Engine, "_round_driver_wanted", lambda *_: False)
    monkeypatch.setattr(
        spec_select,
        "choose",
        lambda *a, **k: spec_select.SpecChoice("none", None, "off"),
    )
    from yunshu_engine.blocks import linear as lane_linear

    monkeypatch.setattr(
        lane_linear, "convert", lambda lm: {"converted": 0, "skipped": []}
    )
    from yunshu_engine.arch.qwen35 import tree_verify

    monkeypatch.setattr(tree_verify, "lane_projections", lambda lm: {})
    from yunshu_engine.kernels import buffer_cache

    def stop(*_a, **_k):
        raise _StopError

    monkeypatch.setattr(buffer_cache, "install", stop)
    monkeypatch.setattr(buffer_cache, "auto_limit_gib", lambda *_: 0)
    eng = object.__new__(Engine)
    eng._config = {"model_type": model_type}
    eng._model = SimpleNamespace(
        language_model=SimpleNamespace(args=SimpleNamespace(tie_word_embeddings=False))
    )
    eng._apc_backend = None
    with pytest.raises(_StopError):
        build_batch_runner(eng, "/nonexistent")
    return eng


def test_refused_spec_family_is_counted_as_spec_unsupported(monkeypatch):
    assert Engine.is_spec_model_type("qwen3_5") is True
    fallbacks.reset()
    _build_refused(monkeypatch, "qwen3_5")
    entry = fallbacks.counts()["spec_unsupported"]
    assert entry["count"] == 1
    assert "qwen3_5" in entry["first"]


def test_non_spec_family_is_not_counted(monkeypatch):
    assert Engine.is_spec_model_type("gemma4") is False
    fallbacks.reset()
    _build_refused(monkeypatch, "gemma4")
    assert "spec_unsupported" not in fallbacks.counts()
