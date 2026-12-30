"""MiniCPM-o 5.5 has a video processor and a video token, and a template that refuses a video part: every video of
a request was answered with that refusal."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")

from yunshu_engine.arch import registry
from yunshu_engine.engine_media import MediaMixin


@pytest.mark.parametrize(
    ("model_type", "whole"), [("minicpmo5_5", False), ("qwen3_vl", True)]
)
def test_a_family_whose_template_takes_frames_gets_frames(model_type, whole):
    engine = object.__new__(MediaMixin)
    engine._config = {"model_type": model_type}
    engine._processor = SimpleNamespace(video_processor=object())
    engine._model = SimpleNamespace(config=SimpleNamespace(video_token_id=7))
    assert engine._video_native is whole
    assert registry.traits(model_type).video_as_frames is not whole
