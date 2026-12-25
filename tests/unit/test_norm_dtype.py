"""A norm with fp32 weights keeps bf16 activations bf16 (kernels/norm_dtype.py), on the CPU stream."""

import mlx.core as mx
import mlx.nn as nn

from yunshu_engine.kernels.norm_dtype import keep_input_dtype


def test_only_the_wide_norm_changes_and_only_its_dtype():
    with mx.stream(mx.cpu):
        model = nn.Sequential(nn.RMSNorm(8), nn.RMSNorm(8))
        model.layers[1].weight = model.layers[1].weight.astype(mx.bfloat16)
        x = mx.random.normal((2, 8)).astype(mx.bfloat16)
        before = model.layers[0](x)
        assert before.dtype == mx.float32
        assert keep_input_dtype(model) == 1 and keep_input_dtype(model) == 0
        after = model.layers[0](x)
        assert after.dtype == mx.bfloat16
        assert mx.allclose(after, before.astype(mx.bfloat16)).item()
        assert model.layers[0](x.astype(mx.float32)).dtype == mx.float32


def test_a_draft_head_with_fp32_norms_hands_bf16_to_the_vocabulary_head():
    """The Qwen3.5 checkpoints store the MTP head's norms in fp32: every head loader goes through ``load_quantized_head``."""
    from mlx.utils import tree_flatten

    from yunshu_engine.head_loading import load_quantized_head

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 8, bias=False)
            self.norm = nn.RMSNorm(8)

        def __call__(self, x):
            return self.norm(self.fc(x))

    head = Head()
    weights = {
        k: v.astype(mx.float32 if "norm" in k else mx.bfloat16)
        for k, v in tree_flatten(head.parameters())
    }
    load_quantized_head(head, weights, lambda *_: False, "test head")
    assert head.norm.weight.dtype == mx.float32
    assert head(mx.ones((1, 8), dtype=mx.bfloat16)).dtype == mx.bfloat16


def test_the_norm_before_the_vocabulary_head_can_stay_wide():
    with mx.stream(mx.cpu):

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = [nn.RMSNorm(8)]
                self.norm = nn.RMSNorm(8)

        model = Model()
        assert keep_input_dtype(model, keep_final=True) == 1
        x = mx.ones((1, 8), dtype=mx.bfloat16)
        assert model.layers[0](x).dtype == mx.bfloat16
        assert model.norm(x).dtype == mx.float32


def test_the_exact_form_is_the_default(monkeypatch):
    from yunshu_engine import settings

    assert settings.get("YUNSHU_BF16_ACTIVATIONS") is False
    monkeypatch.setenv("YUNSHU_BF16_ACTIVATIONS", "1")
    assert settings.get("YUNSHU_BF16_ACTIVATIONS") is True


def test_a_served_target_changes_only_when_the_setting_asks(monkeypatch):
    from yunshu_engine.kernels.norm_dtype import serve

    with mx.stream(mx.cpu):

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = [nn.RMSNorm(8)]

        model = Model()
        x = mx.ones((1, 8), dtype=mx.bfloat16)
        monkeypatch.delenv("YUNSHU_BF16_ACTIVATIONS", raising=False)
        assert serve(model) == 0 and model.layers[0](x).dtype == mx.float32
        monkeypatch.setenv("YUNSHU_BF16_ACTIVATIONS", "1")
        assert serve(model) == 1 and model.layers[0](x).dtype == mx.bfloat16
