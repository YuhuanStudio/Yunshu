"""Checkpoints no engine can serve are refused at load with a message naming why (TP-P6 diffusion LMs, TP-P7 flat image layouts)."""

from __future__ import annotations

import asyncio
import json

import pytest

from yunshu_engine.exceptions import ModelLoadError
from yunshu_engine.model_manager import ModelType, instantiate_engine


def _config(tmp_path, model_type, name="m"):
    d = tmp_path / name
    d.mkdir()
    (d / "config.json").write_text(
        json.dumps({"model_type": model_type, "architectures": ["X"]})
    )
    return str(d)


@pytest.mark.parametrize(
    "model_type", ["diffusion_gemma", "llada2_moe", "nemotron_labs_diffusion", "sdar"]
)
@pytest.mark.parametrize("kind", [None, ModelType.LLM, ModelType.VLM])
def test_diffusion_lm_load_is_refused(tmp_path, model_type, kind):
    path = _config(tmp_path, model_type)
    with pytest.raises(ModelLoadError) as err:
        asyncio.run(instantiate_engine(kind, path))
    assert model_type in str(err.value)
    assert "diffusion language model" in str(err.value)
    assert "not supported yet" in str(err.value)


def test_diffusion_lm_type_is_normalised(tmp_path):
    path = _config(tmp_path, "Nemotron-Labs-Diffusion")
    with pytest.raises(ModelLoadError):
        asyncio.run(instantiate_engine(ModelType.LLM, path))


def test_ordinary_llm_is_not_refused(tmp_path):
    from yunshu_engine.model_manager import _diffusion_lm_blocker

    assert _diffusion_lm_blocker(_config(tmp_path, "qwen3")) is None
    assert _diffusion_lm_blocker(str(tmp_path / "missing")) is None


def test_flat_image_layout_is_refused(tmp_path):
    d = tmp_path / "Lance-3B"
    d.mkdir()
    (d / "model.safetensors").write_bytes(b"")
    with pytest.raises(ModelLoadError) as err:
        asyncio.run(instantiate_engine(ModelType.IMAGE_GEN, str(d)))
    assert "flat layout" in str(err.value)
    assert err.value.model_name == "Lance-3B"


def test_pipeline_image_layout_passes_the_check(tmp_path):
    from yunshu_engine.arch.formats import engine_kind

    (tmp_path / "transformer").mkdir()
    assert engine_kind.image_layout_blocker(tmp_path) is None
