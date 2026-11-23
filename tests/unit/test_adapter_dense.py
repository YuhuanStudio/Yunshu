"""The dense family as a FamilyAdapter (arch/dense/adapter.py) against the old DenseLayer: same answers.

``ADAPTER.probe`` must equal ``DenseLayer.supports`` on a dense fake and on the three non-dense fakes (QK-norm,
sliding window, float projections); ``ComposedLayer(ADAPTER, lm).decode_set`` must build a ``dense.DenseBatch``;
the caps must equal ``DenseLayer.caps``.
"""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
pytest.importorskip("mlx_lm")

from tests.unit.test_round_driver_dense import cpu_device, tiny_dense  # noqa: E402, F401
from yunshu_engine.arch.dense.adapter import ADAPTER  # noqa: E402
from yunshu_engine.arch.generic.adapter import ADAPTER as GENERIC  # noqa: E402
from yunshu_engine.round_driver import dense, textlm  # noqa: E402
from yunshu_engine.round_driver.composed import ComposedLayer  # noqa: E402
from yunshu_engine.round_driver.layer import DenseLayer  # noqa: E402


def _quantized_dense():
    model = tiny_dense()
    nn.quantize(model, group_size=64, bits=4)
    return model


def _qk_norm_model():
    from mlx_lm.models import qwen3

    from tests.unit.test_round_driver_dense import VOCAB

    cfg = dict(
        model_type="qwen3",
        hidden_size=64,
        num_hidden_layers=1,
        intermediate_size=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        rms_norm_eps=1e-6,
        vocab_size=VOCAB,
        max_position_embeddings=512,
        rope_theta=1e6,
        tie_word_embeddings=True,
    )
    model = qwen3.Model(qwen3.ModelArgs.from_dict(cfg))
    nn.quantize(model, group_size=64, bits=4)
    return model


def _sliding_window_model():
    model = _quantized_dense()
    model.layers[0].self_attn.window_size = 8  # a sliding-window attention block
    return model


def _float_model():
    return tiny_dense()  # unquantized projections: a batched GEMM is not row-exact


def test_identity_fields_match_the_old_dense_layer():
    assert ADAPTER.name == "dense"
    assert ADAPTER.arch == "dense"
    assert ADAPTER.exclusive is False
    assert ADAPTER.aligned_spans is False
    assert ADAPTER.scoring_span == GENERIC.scoring_span
    assert ADAPTER.init is GENERIC.init
    assert ADAPTER.caps == DenseLayer.caps


def test_probe_equals_the_old_supports_on_a_dense_model():
    lm = textlm.TextLM(_quantized_dense())
    assert DenseLayer.supports(lm) is True
    assert ADAPTER.probe(lm) == DenseLayer.supports(lm) == True  # noqa: E712


@pytest.mark.parametrize(
    "build",
    [_qk_norm_model, _sliding_window_model, _float_model],
    ids=["qk-norm", "sliding-window", "unquantized"],
)
def test_probe_equals_the_old_supports_on_non_dense_models(build):
    lm = textlm.TextLM(build())
    assert DenseLayer.supports(lm) is False
    assert ADAPTER.probe(lm) == DenseLayer.supports(lm)


def test_composed_layer_builds_the_dense_batch_and_reports_the_old_caps():
    lm = textlm.TextLM(_quantized_dense())
    layer = ComposedLayer(ADAPTER, lm)
    assert type(layer.decode_set("bf16")) is dense.DenseBatch
    # "auto" is not a KV format for either layer: both refuse it the same way
    for build in (lambda: ComposedLayer(ADAPTER, lm), lambda: DenseLayer(lm)):
        with pytest.raises(ValueError, match="unknown KV format"):
            build().decode_set("auto")
    assert layer.caps == DenseLayer.caps
    assert layer.name == DenseLayer.name == "dense"
