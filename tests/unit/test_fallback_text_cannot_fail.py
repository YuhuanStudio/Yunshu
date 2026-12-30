"""A fallback's text never fails or hangs the request that hit it, and a float hyper-connection is not affine."""

from __future__ import annotations

import pytest

from yunshu_engine import fallbacks


@pytest.fixture(autouse=True)
def _clean():
    fallbacks.reset()
    yield
    fallbacks.reset()


def test_a_text_probe_that_records_a_fallback_does_not_deadlock() -> None:
    def probe() -> str:
        fallbacks.record("inner", "found while describing the outer one")
        return "outer"

    assert fallbacks.record("outer", probe)
    got = fallbacks.counts()
    assert got["outer"] == {"count": 1, "first": "outer"} and got["inner"]["count"] == 1


def test_a_text_probe_that_raises_is_counted_and_named() -> None:
    def probe() -> str:
        raise AttributeError("'Linear' object has no attribute 'bits'")

    assert fallbacks.record("broken_text", probe)
    got = fallbacks.counts()["broken_text"]
    assert got["count"] == 1 and "AttributeError" in got["first"]


def test_a_float_hyper_connection_is_refused_as_not_affine() -> None:
    nn = pytest.importorskip("mlx.nn")
    from yunshu_engine.arch.qwen4.kernels import tf_hc_forward

    module = nn.Module()
    module.input_mix_weight_down = nn.Linear(8, 4, bias=False)
    module.input_mix_weight_up = nn.Linear(4, 8, bias=False)
    assert tf_hc_forward._plan(module) is None
    said = fallbacks.counts()["tf_hc_plan"]["first"]
    assert "ValueError: not affine" in said, said


def test_uninstall_leaves_what_someone_else_put_back(monkeypatch):
    """A test's stand-in under the installed loop: once it is gone, uninstall must not bring it back."""
    from yunshu_engine.arch.qwen4.family import qwen4_first_module
    from yunshu_engine.arch.qwen4.kernels import tf_hc_forward

    language = qwen4_first_module("language")
    if language is None:
        pytest.skip("mlx_vlm without a Qwen4 module")
    cls = language.Qwen4ExpBatchInvariantForward
    tf_hc_forward.uninstall()
    real = cls._model
    with monkeypatch.context() as patch:
        patch.setattr(cls, "_model", lambda *a, **k: "stand-in")
        from yunshu_engine.blocks.owned import instance_class

        verifier = cls()
        instance_class(verifier)
        assert tf_hc_forward.install(verifier)
    assert cls._model is real
    tf_hc_forward.uninstall()
    assert cls._model is real
