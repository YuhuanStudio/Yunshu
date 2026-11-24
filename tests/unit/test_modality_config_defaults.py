"""Modality engines read the checkpoint's own config instead of guessing: a corrupt or unsupported pooling spec is refused,
an OCR model without a patch size reports no image tokens."""

import json

import pytest

from yunshu_engine.ane_embedding import _model_is_mean_pooled
from yunshu_engine.text_embedder import _pooling_from_spec


def _spec(tmp_path, body: str):
    d = tmp_path / "1_Pooling"
    d.mkdir()
    p = d / "config.json"
    p.write_text(body)
    return p


@pytest.mark.parametrize(
    ("spec", "want"),
    [
        ({"pooling_mode_cls_token": True}, "CLS"),
        ({"pooling_mode_lasttoken": True}, "LAST"),
        ({"pooling_mode_mean_tokens": True}, "MEAN"),
        ({}, "MEAN"),
    ],
)
def test_pooling_spec_modes(tmp_path, spec, want):
    assert _pooling_from_spec(str(_spec(tmp_path, json.dumps(spec)))) == want


@pytest.mark.parametrize(
    "flag", ["pooling_mode_max_tokens", "pooling_mode_mean_sqrt_len_tokens"]
)
def test_unsupported_pooling_mode_is_refused(tmp_path, flag):
    with pytest.raises(ValueError, match=flag):
        _pooling_from_spec(str(_spec(tmp_path, json.dumps({flag: True}))))


def test_corrupt_pooling_spec_is_refused_not_served_as_mean(tmp_path):
    p = _spec(tmp_path, "{not json")
    with pytest.raises(ValueError, match="unreadable"):
        _pooling_from_spec(str(p))
    with pytest.raises(ValueError, match="unreadable"):
        _model_is_mean_pooled(str(tmp_path))


def test_ocr_image_tokens_unknown_without_patch_size(tmp_path, monkeypatch):
    from PIL import Image

    from yunshu_engine.ocr_engine import OCREngine

    img = tmp_path / "a.png"
    Image.new("RGB", (280, 140)).save(img)
    eng = OCREngine.__new__(OCREngine)
    monkeypatch.setattr(eng, "_get_vision_config", lambda: {}, raising=False)
    assert eng._estimate_image_tokens(str(img)) == 0
    monkeypatch.setattr(
        eng,
        "_get_vision_config",
        lambda: {"patch_size": 14, "spatial_merge_size": 2},
        raising=False,
    )
    assert eng._estimate_image_tokens(str(img)) == (10 * 20) // 4
