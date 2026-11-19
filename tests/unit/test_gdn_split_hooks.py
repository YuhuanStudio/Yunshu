"""The family-neutral split-prefill install (kernels.gdn_prefill.install_split_hooks) on any GatedDeltaNet class."""

from __future__ import annotations

import pytest

pytest.importorskip("mlx_vlm")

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

    def _supports_batch_invariant_decode(self):
        return self._supported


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
    with gdn_prefill.prefill_scope():
        assert lm._supports_batch_invariant_decode() is False
    assert FakeLM(False)._supports_batch_invariant_decode() is False


def test_the_conv_takes_the_plain_prefill_conv_inside_prefill_math() -> None:
    lm = FakeLM()
    gdn_prefill.install_split_hooks(lm, FakeGDN)
    gdn_prefill._STATE.update(enabled=True, split=True)
    layer = FakeGDN()
    assert layer._causal_conv1d_decode(1) == "decode-conv"
    with gdn_prefill.prefill_scope():
        assert layer._causal_conv1d_decode(1) == "prefill-conv"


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
    assert FakeGDN._causal_conv1d_decode._yunshu_split_prefill is True
    assert lm._supports_batch_invariant_decode._yunshu_split_prefill is True
    assert FakeGDN._yunshu_fused_conv is True


def test_the_qwen35_hook_uses_the_shared_install() -> None:
    import inspect

    from yunshu_engine.arch.qwen35.hooks import Qwen35Hooks

    assert "install_split_hooks" in inspect.getsource(Qwen35Hooks.install_split_prefill)
