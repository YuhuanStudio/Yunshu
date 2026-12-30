"""The family-neutral split-prefill install (kernels.gdn_prefill.install_split_hooks) on any GatedDeltaNet class."""

from __future__ import annotations

import pytest

pytest.importorskip("mlx_vlm")

from tests.support.split_plans import SPLIT
from yunshu_engine import arithmetic_id
from yunshu_engine.blocks.gdn_window import GDNWindowRecurrence  # noqa: E402
from yunshu_engine.kernels import gdn_prefill  # noqa: E402


class FakeGDN:
    def __call__(self, inputs, mask=None, cache=None, **kwargs):
        return "upstream-call"

    def _normalize_qk(self, q, k):
        return q, k

    def _causal_conv1d_decode(self, inputs):
        return "decode-conv"

    conv1d = staticmethod(lambda inputs: "prefill-conv")


class FakeLM:
    def __init__(self, supported=True):
        self._supported = supported
        self.gdn = FakeGDN()

    def _supports_batch_invariant_decode(self):
        return self._supported

    def named_modules(self):
        return [("gdn", self.gdn)]


@pytest.fixture(autouse=True)
def _restore_state():
    saved = dict(gdn_prefill._STATE)
    yield
    gdn_prefill._STATE.clear()
    gdn_prefill._STATE.update(saved)


def test_the_decode_forward_is_refused_inside_prefill_math_only(monkeypatch) -> None:
    lm = FakeLM(True)
    gdn_prefill.install_split_hooks(lm, FakeGDN)
    gdn_prefill._STATE.update(enabled=True, split=True)
    assert (
        lm._supports_batch_invariant_decode() is True
    )  # outside prefill math: the model's own answer
    with gdn_prefill.prefill_scope(True):
        assert lm._supports_batch_invariant_decode() is False
    assert FakeLM(False)._supports_batch_invariant_decode() is False


def test_the_conv_takes_the_plain_prefill_conv_inside_prefill_math() -> None:
    lm = FakeLM()
    gdn_prefill.install_split_hooks(lm, FakeGDN)
    gdn_prefill._STATE.update(enabled=True, split=True)
    layer = lm.gdn
    assert layer._causal_conv1d_decode(1) == "decode-conv"
    with gdn_prefill.prefill_scope(True):
        assert layer._causal_conv1d_decode(1) == "prefill-conv"
        assert FakeGDN()._causal_conv1d_decode(1) == "decode-conv"


def test_the_install_is_idempotent_and_marks_what_it_patched() -> None:
    lm = FakeLM()
    gdn_prefill.install_split_hooks(lm, FakeGDN)
    first = (
        lm._supports_batch_invariant_decode,
        FakeGDN._causal_conv1d_decode,
        FakeGDN.__call__,
    )
    gdn_prefill.install_split_hooks(lm, FakeGDN)
    assert (
        lm._supports_batch_invariant_decode,
        FakeGDN._causal_conv1d_decode,
        FakeGDN.__call__,
    ) == first
    assert not getattr(FakeGDN._causal_conv1d_decode, "_yunshu_split_prefill", False)
    assert lm._supports_batch_invariant_decode._yunshu_split_prefill is True
    # the GDN module is owned in place (same class name and module, a mixin in front), once; nothing replaced the class's __call__
    from yunshu_engine.blocks import owned

    assert owned.is_owned(lm.gdn) and owned.base_class(type(lm.gdn)) is FakeGDN
    assert type(lm.gdn).__name__ == "FakeGDN"


def test_the_qwen35_hook_uses_the_shared_install(monkeypatch) -> None:
    from mlx_vlm.models.qwen3_5.language import Qwen3_5GatedDeltaNet

    from yunshu_engine.arch.qwen35 import attn_split
    from yunshu_engine.arch.qwen35.hooks import Qwen35Hooks
    from yunshu_engine.kernels import gdn_prefill

    calls: list = []
    monkeypatch.setattr(
        gdn_prefill, "install_split_hooks", lambda lm, cls: calls.append((lm, cls))
    )
    monkeypatch.setattr(attn_split, "install", lambda lm, pred: None)
    lm = object()
    assert Qwen35Hooks().install_split_prefill(lm) == "split64-v1"
    assert calls == [(lm, Qwen3_5GatedDeltaNet)]


def test_step_mode_keeps_the_per_token_kernel_in_split_prefill(monkeypatch) -> None:
    from mlx_vlm.models.qwen3_5 import gated_delta as gd

    from yunshu_engine.kernels import gdn_prefill

    calls: list = []
    monkeypatch.setattr(
        gd, "gated_delta_kernel", lambda *a, **k: calls.append("step") or ("y", "s")
    )
    for key, value in {
        "installed": False,
        "enabled": False,
        "chunked": True,
        "bypass": 0,
    }.items():
        monkeypatch.setitem(gdn_prefill._STATE, key, value)
    monkeypatch.setattr(
        gdn_prefill, "chunked_padded", lambda *a: calls.append("chunked")
    )
    assert GDNWindowRecurrence.install(chunked=False)
    assert arithmetic_id.gdn_id(SPLIT) == "gdn-step-split-v1"
    import mlx.core as mx

    q = mx.zeros((1, 128, 2, 4))
    g = mx.zeros((1, 128, 2))
    with gdn_prefill.prefill_scope(True):
        gdn_prefill._STATE["kernel"](q, q, q, g, g, mx.zeros((1, 2, 4, 4)))
    assert calls == ["step"]
