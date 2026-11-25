"""ANE compile refuses a CLS/LAST pooled embedding model (the CoreML wrapper only implements mean pooling), so
the caller falls back to the MLX engine instead of serving the wrong vectors. Drives compile_model itself."""

from __future__ import annotations

import json

import pytest

from yunshu_engine import ane_embedding


def _model_dir(tmp_path, **pooling):
    d = tmp_path / "model"
    (d / "1_Pooling").mkdir(parents=True)
    (d / "1_Pooling" / "config.json").write_text(json.dumps(pooling))
    return d


def test_pooling_detection(tmp_path):
    assert (
        ane_embedding._model_is_mean_pooled(str(tmp_path)) is True
    )  # no config -> assume mean
    cls = _model_dir(
        tmp_path, pooling_mode_cls_token=True, pooling_mode_mean_tokens=False
    )
    assert ane_embedding._model_is_mean_pooled(str(cls)) is False


def test_compile_model_refuses_a_cls_pooled_model(tmp_path, monkeypatch):
    monkeypatch.setattr(ane_embedding, "_HAS_COREMLTOOLS", True)
    cfg = ane_embedding.ANEEmbeddingConfig(
        model_name=str(tmp_path),
        compile_on_init=False,
        cache_dir=str(tmp_path / "cache"),
    )
    proc = ane_embedding.ANEEmbeddingProcessor(cfg)
    cls = _model_dir(
        tmp_path, pooling_mode_cls_token=True, pooling_mode_mean_tokens=False
    )
    with pytest.raises(RuntimeError, match="refused"):
        proc.compile_model(str(cls))
    assert not proc.is_compiled()
