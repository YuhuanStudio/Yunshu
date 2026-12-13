"""SPEC-34: the GLM-OCR vision tower as engine tasks. Only GLM-OCR's tower and only with slicing on; everything else
keeps the single prepare_media task."""

from __future__ import annotations

import asyncio
import types

from yunshu_engine import vision_steps
from yunshu_engine.engine import Engine


def _tower(module: str):
    cls = type("VisionModel", (), {"blocks": [], "downsample": object()})
    cls.__module__ = module
    return cls()


def test_supported_only_for_the_glm_ocr_tower():
    ok = types.SimpleNamespace(vision_tower=_tower("mlx_vlm.models.glm_ocr.vision"))
    other = types.SimpleNamespace(vision_tower=_tower("mlx_vlm.models.qwen3_vl.vision"))
    assert vision_steps.supported(ok)
    assert not vision_steps.supported(other)
    assert not vision_steps.supported(types.SimpleNamespace())


def _engine(model):
    eng = Engine.__new__(Engine)
    eng._model = model
    eng._batch_runner = types.SimpleNamespace()
    return eng


def test_stage_vision_declines_when_off_or_not_glm_ocr_or_other_media(monkeypatch):
    ok = types.SimpleNamespace(vision_tower=_tower("mlx_vlm.models.glm_ocr.vision"))
    other = types.SimpleNamespace(vision_tower=_tower("mlx_vlm.models.qwen3_vl.vision"))

    async def run(model, slice_ms, images=("a.png",), audio=(), videos=None):
        monkeypatch.setenv("YUNSHU_AUX_SLICE_MS", str(slice_ms))
        return await _engine(model)._stage_vision(
            [], list(images), list(audio), False, None, videos, None
        )

    assert asyncio.run(run(ok, 0)) is None
    assert asyncio.run(run(other, 40)) is None
    assert asyncio.run(run(ok, 40, images=())) is None
    assert asyncio.run(run(ok, 40, audio=("x.wav",))) is None
