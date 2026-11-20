"""Tree-verify shape gate: one named constant, and the counter names the first failed check."""

from dataclasses import replace
from types import SimpleNamespace

from yunshu_engine import fallbacks
from yunshu_engine.arch.qwen35 import tree_verify as tv
from yunshu_engine.kernels import ragged_attention as ra


def _model(head_k=128):
    attn = SimpleNamespace(
        is_linear=False,
        self_attn=SimpleNamespace(
            head_dim=256, num_attention_heads=8, num_key_value_heads=1
        ),
    )
    lin = SimpleNamespace(
        is_linear=True,
        linear_attn=SimpleNamespace(
            head_k_dim=head_k, head_v_dim=128, conv_kernel_size=4
        ),
    )
    return SimpleNamespace(layers=[attn, lin])


def test_shape_constant_is_the_named_tuple():
    assert tv.TreeVerifyShape(128, 128, 4, 256, 8) == tv.TREE_VERIFY_SHAPE


def test_monkeypatched_head_k_is_named_with_its_layer(monkeypatch):
    monkeypatch.setattr(
        tv, "TREE_VERIFY_SHAPE", replace(tv.TREE_VERIFY_SHAPE, head_k=64)
    )
    reason = tv._shape_mismatch(_model())
    assert reason is not None
    assert "head_k" in reason and "layer 1" in reason


def test_real_constants_accept_the_matching_layers():
    assert tv._shape_mismatch(_model()) is None


def test_supported_counts_the_first_failed_check(monkeypatch):
    monkeypatch.setattr(ra, "tile_ready", lambda: True)
    fallbacks.reset()
    assert tv.supported(object()) is False
    assert "Qwen3_5Model" in fallbacks.counts()["tree_verify_unsupported"]["first"]
