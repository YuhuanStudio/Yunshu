"""Pooled hidden-state embeddings: backbone resolution, pooling modes, normalisation."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import pytest

from yunshu_engine.hidden_pooling import pooled_embeddings, resolve_backbone


class _Tok:
    def encode(self, text):
        return [ord(c) % 7 for c in text]


class _Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(7, 4)

    def __call__(self, ids):
        return self.emb(ids)


class _Lm(nn.Module):  # applies a "head": returns logits, the backbone is .model
    def __init__(self):
        super().__init__()
        self.model = _Backbone()
        self.head = nn.Linear(4, 9)

    def __call__(self, ids):
        return self.head(self.model(ids))


class _Vlm(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = _Lm()


def test_backbone_resolution_skips_the_lm_head():
    vlm = _Vlm()
    assert resolve_backbone(vlm) is vlm.language_model.model
    lm = _Lm()
    assert resolve_backbone(lm) is lm.model


def test_mean_cls_last_and_normalisation():
    model = _Vlm()
    hidden = model.language_model.model(mx.array([_Tok().encode("abc")]))
    for mode, want in (
        ("MEAN", mx.mean(hidden, axis=1)),
        ("CLS", hidden[:, 0, :]),
        ("LAST", hidden[:, -1, :]),
    ):
        raw = pooled_embeddings(model, _Tok(), ["abc"], mode, normalize=False)[0]
        assert mx.allclose(mx.array(raw), want.reshape(-1), atol=1e-6).item()
        unit = pooled_embeddings(model, _Tok(), ["abc"], mode)[0]
        assert math.isclose(sum(x * x for x in unit), 1.0, rel_tol=1e-5)


def test_empty_text_gives_an_empty_vector_and_bad_pooling_is_refused():
    model = _Lm()
    assert pooled_embeddings(model, _Tok(), ["", "ab"])[0] == []
    with pytest.raises(ValueError, match="pooling"):
        pooled_embeddings(model, _Tok(), ["ab"], "MAX")
