"""The chunked GatedDeltaNet core serves prefill chunks only, only when enabled, and names itself
in the APC key."""

import pytest

mx = pytest.importorskip("mlx.core")
gd = pytest.importorskip("mlx_vlm.models.qwen3_5.gated_delta")

from tests.support.split_plans import NO_SPLIT
from yunshu_engine import arithmetic_id
from yunshu_engine.blocks.gdn_window import GDNWindowRecurrence  # noqa: E402
from yunshu_engine.kernels import gdn_prefill  # noqa: E402


@pytest.fixture(autouse=True)
def _no_stale_gdn_records(monkeypatch):
    """A test that installs the split hooks over a FAKE ``_causal_conv1d_decode`` (monkeypatched) leaves the kernel's PatchSet holding the
    fake as "the value to restore"; the next uninstall / restore_all in that worker puts the fake string-returning function back on the real
    mlx_vlm class ('Invalid type str received in array initialization' in every later GatedDeltaNet decode). This fixture depends on
    ``monkeypatch`` so it is torn down first: the records are restored while the fake is still the class value, then monkeypatch puts the real
    one back."""
    yield
    gdn_prefill._PATCHES.restore()
    gdn_prefill._STATE["installed"] = False


@pytest.fixture
def patched(monkeypatch):
    calls = []
    monkeypatch.setattr(
        mx.fast,
        "gated_delta_update",
        lambda *a: calls.append("fast") or "fast",
        raising=False,
    )
    monkeypatch.setattr(
        gd, "gated_delta_kernel", lambda *a: calls.append("step") or "step"
    )
    monkeypatch.setitem(gdn_prefill._STATE, "installed", False)
    monkeypatch.setitem(gdn_prefill._STATE, "enabled", False)
    return calls


def test_dispatch_by_chunk_length_and_enable(patched):
    assert arithmetic_id.gdn_id(NO_SPLIT) == "gdn-step"
    assert GDNWindowRecurrence.install()
    assert arithmetic_id.gdn_id(NO_SPLIT) == f"gdn-chunked-ge{gdn_prefill.MIN_TOKENS}"
    kernel = gdn_prefill._STATE["kernel"]
    long = mx.zeros((1, gdn_prefill.MIN_TOKENS, 1, 1))
    short = mx.zeros((1, gdn_prefill.MIN_TOKENS - 1, 1, 1))
    g3 = mx.zeros((1, 1, 1))
    state = mx.zeros((1,))
    assert kernel(long, long, long, g3, g3, state) == "fast"
    assert kernel(short, short, short, g3, g3, state) == "step"
    assert kernel(long, long, long, mx.zeros((1, 1, 1, 1)), g3, state) == "step"
    gdn_prefill.disable()
    assert arithmetic_id.gdn_id(NO_SPLIT) == "gdn-step"
    assert kernel(long, long, long, g3, g3, state) == "step"


def test_prefill_scope_is_nested_and_exception_safe():
    assert not gdn_prefill.in_prefill()
    with gdn_prefill.prefill_scope(True):
        assert gdn_prefill.in_prefill()
        with pytest.raises(RuntimeError), gdn_prefill.prefill_scope(True):
            assert gdn_prefill.in_prefill()
            raise RuntimeError("cancelled prompt")
        assert gdn_prefill.in_prefill()
    assert not gdn_prefill.in_prefill()


@pytest.mark.parametrize("rows", [1, 2, 31, 63, 64, 65, 128])
def test_chunked_padding_is_an_identity_suffix(monkeypatch, rows):
    # Inspect lazy arrays on the CPU; no Metal command is needed for the mock.
    with mx.stream(mx.cpu):
        q = mx.ones((1, rows, 2, 4))
        v = mx.ones((1, rows, 4, 4))
        g = mx.full((1, rows, 4), 0.5)
        beta = mx.full(g.shape, 0.75)
        state = mx.ones((1, 4, 4, 4))
        calls = []

        def fast(qp, kp, vp, gp, bp, st, mask):
            pad = (-rows) % 64
            assert qp.shape[1] == rows + pad
            assert st is state
            if pad:
                assert mx.all(qp[:, rows:] == 0).item()
                assert mx.all(kp[:, rows:] == 0).item()
                assert mx.all(vp[:, rows:] == 0).item()
                assert mx.all(gp[:, rows:] == 1).item()
                assert mx.all(bp[:, rows:] == 0).item()
            calls.append(True)
            return vp, st

        monkeypatch.setattr(mx.fast, "gated_delta_update", fast)
        out, got = gdn_prefill.chunked_padded(q, q, v, g, beta, state)
        assert out.shape == v.shape and got is state and calls == [True]


def test_split_gdn_dispatch_is_confined_to_prompt_scope(patched, monkeypatch):
    GDNWindowRecurrence.install()
    calls = []
    monkeypatch.setattr(
        gdn_prefill, "chunked_padded", lambda *args: calls.append("padded") or "padded"
    )
    q = mx.zeros((1, 1, 1, 1))
    gates = mx.zeros((1, 1, 1))
    state = mx.zeros((1,))
    kernel = gdn_prefill._STATE["kernel"]
    assert kernel(q, q, q, gates, gates, state) == "step"
    with gdn_prefill.prefill_scope(True):
        assert kernel(q, q, q, gates, gates, state) == "padded"
    assert kernel(q, q, q, gates, gates, state) == "step"
    assert calls == ["padded"]


def test_singleton_prompt_keeps_prefill_forward_and_convolution(monkeypatch):
    from types import SimpleNamespace

    from mlx_vlm.models.qwen3_5.language import Qwen3_5GatedDeltaNet

    monkeypatch.setitem(gdn_prefill._STATE, "enabled", True)
    monkeypatch.setattr(
        Qwen3_5GatedDeltaNet, "_causal_conv1d_decode", lambda *args: "decode-conv"
    )
    layer = Qwen3_5GatedDeltaNet.__new__(Qwen3_5GatedDeltaNet)
    layer.conv1d = lambda x: "prefill-conv"
    lm = SimpleNamespace(
        _supports_batch_invariant_decode=lambda: True,
        named_modules=lambda: [("", layer)],
    )
    from yunshu_engine.arch.qwen35.hooks import Qwen35Hooks

    assert Qwen35Hooks().install_split_prefill(lm) == "split64-v1"
    assert lm._supports_batch_invariant_decode()
    assert Qwen3_5GatedDeltaNet._causal_conv1d_decode(layer, None) == "decode-conv"
    with gdn_prefill.prefill_scope(True):
        assert not lm._supports_batch_invariant_decode()
        assert layer._causal_conv1d_decode(None) == "prefill-conv"
        assert Qwen3_5GatedDeltaNet._causal_conv1d_decode(layer, None) == "decode-conv"
    assert lm._supports_batch_invariant_decode()
