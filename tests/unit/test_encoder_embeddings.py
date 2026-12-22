"""BERT-family sentence encoders are served as embedders (B-018): classified, loaded and pooled as their
sentence-transformers spec says, on a tiny real checkpoint."""

from __future__ import annotations

import json

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm.models.bert")

from yunshu_engine.encoder_embedding_engine import EncoderEmbeddingEngine  # noqa: E402
from yunshu_engine.model_manager import (  # noqa: E402
    ModelType,
    _detect_model_type,
    _embedding_engine_class,
)

CONFIG = {
    "architectures": ["BertModel"],
    "model_type": "bert",
    "vocab_size": 16,
    "hidden_size": 8,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "intermediate_size": 16,
    "max_position_embeddings": 32,
}


def _checkpoint(tmp_path, pooling=None, arch="BertModel"):
    from mlx.utils import tree_flatten
    from mlx_vlm.models.bert import ModelConfig
    from mlx_vlm.models.bert.bert import Model

    d = tmp_path / "m"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({**CONFIG, "architectures": [arch]}))
    mx.random.seed(0)
    model = Model(ModelConfig.from_dict(dict(CONFIG)))
    mx.save_safetensors(
        str(d / "model.safetensors"), dict(tree_flatten(model.parameters()))
    )
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "a", "b", "c", "d"]
    (d / "vocab.txt").write_text("\n".join(vocab))
    (d / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "BertTokenizer", "model_max_length": 32})
    )
    if pooling:
        (d / "1_Pooling").mkdir()
        (d / "1_Pooling" / "config.json").write_text(json.dumps({pooling: True}))
    return d


def test_an_encoder_is_an_embedder_not_a_chat_model(tmp_path):
    d = _checkpoint(tmp_path)
    assert _detect_model_type(str(d)) is ModelType.EMBEDDING
    assert _embedding_engine_class(str(d)) is EncoderEmbeddingEngine


def test_a_token_classifier_is_not_served_as_an_embedder(tmp_path):
    d = _checkpoint(tmp_path, arch="BertForTokenClassification")
    assert _detect_model_type(str(d)) is ModelType.ENCODER


@pytest.mark.parametrize(
    "pooling", [None, "pooling_mode_cls_token", "pooling_mode_mean_tokens"]
)
def test_the_vectors_are_pooled_as_declared_and_unit_length(tmp_path, pooling):
    engine = EncoderEmbeddingEngine(str(_checkpoint(tmp_path, pooling)))
    engine._load_sync()
    (v, w) = engine.embed(["a b c", "d"])
    assert len(v) == 8 and v != w
    assert sum(x * x for x in v) == pytest.approx(1.0, abs=1e-4)
    cls = engine.pool(["a b c"], "CLS")[0]
    mean = engine.pool(["a b c"], "MEAN")[0]
    assert cls != mean
    want = cls if pooling == "pooling_mode_cls_token" else mean
    norm = sum(x * x for x in want) ** 0.5
    assert v == pytest.approx([x / norm for x in want], abs=1e-5)
