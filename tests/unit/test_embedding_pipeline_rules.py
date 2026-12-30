"""The sentence-transformers pipeline of an embedding checkpoint: the pooling it names in either file format, and a
refusal for what would put the vectors in another space (B-303)."""

import json

import pytest

from yunshu_engine.exceptions import ModelLoadError
from yunshu_engine.text_embedder import TextEmbedder, _pooling_from_spec


def spec(tmp_path, body):
    p = tmp_path / "config.json"
    p.write_text(json.dumps(body))
    return str(p)


@pytest.mark.parametrize(
    "body,want",
    [
        ({"pooling_mode": "cls"}, "CLS"),
        ({"pooling_mode": "mean"}, "MEAN"),
        ({"pooling_mode": ["lasttoken"]}, "LAST"),
        ({"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": False}, "CLS"),
        ({}, "MEAN"),
    ],
)
def test_the_named_pooling_in_either_format(tmp_path, body, want):
    assert _pooling_from_spec(spec(tmp_path, body)) == want


@pytest.mark.parametrize(
    "body",
    [
        {"pooling_mode": "max"},
        {"pooling_mode": "weightedmean"},
        {"pooling_mode_weightedmean_tokens": True},
        {"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": True},
    ],
)
def test_other_or_concatenated_pooling_is_refused(tmp_path, body):
    with pytest.raises(ValueError, match="not supported"):
        _pooling_from_spec(spec(tmp_path, body))


def test_a_dense_projection_is_refused(tmp_path):
    (tmp_path / "modules.json").write_text(
        json.dumps([{"type": "sentence_transformers.models.Dense"}])
    )
    with pytest.raises(ModelLoadError, match="Dense"):
        TextEmbedder(None, None, str(tmp_path))._resolve_embedding_pooling()


@pytest.mark.parametrize("body", [None, [], {"pooling_mode": 1}, {"pooling_mode": [1]}])
def test_malformed_pooling_is_refused(tmp_path, body):
    with pytest.raises(ValueError):
        _pooling_from_spec(spec(tmp_path, body))


@pytest.mark.parametrize("body", [None, {}, ["Dense"], [{"type": None}]])
def test_a_malformed_module_list_is_not_silently_ignored(tmp_path, body):
    (tmp_path / "modules.json").write_text(json.dumps(body))
    with pytest.raises(ModelLoadError, match="modules.json"):
        TextEmbedder(None, None, str(tmp_path))._resolve_embedding_pooling()


def test_encoder_and_text_share_the_pipeline_rules(tmp_path):
    from yunshu_engine.encoder_embedding_engine import EncoderEmbeddingEngine

    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "1_Pooling").mkdir()
    (tmp_path / "1_Pooling" / "config.json").write_text('{"pooling_mode": "cls"}')
    assert EncoderEmbeddingEngine(str(tmp_path)).pooling == "CLS"
    assert TextEmbedder(None, None, str(tmp_path))._resolve_embedding_pooling() == "CLS"
    (tmp_path / "modules.json").write_text(
        '[{"type": "sentence_transformers.models.Dense"}]'
    )
    with pytest.raises(ModelLoadError, match="Dense"):
        EncoderEmbeddingEngine(str(tmp_path))
