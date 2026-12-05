"""One loading path: every checkpoint, text-only ones included, loads through mlx-vlm's model classes.

The text-mode engine, its adapter module and the text library's cache-class branches are gone; mlx-vlm is a core dependency (a
base install used to serve text only with the ``vision`` extra); a model type only the text library implements is refused at
load with one message."""

from __future__ import annotations

import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PY = REPO / "python" / "yunshu_engine"


def test_there_is_no_text_mode_engine_and_no_text_adapter_module():
    assert not (PY / "round_driver" / "textlm.py").exists()
    for name in ("engine.py", "engine_load.py", "runner_build.py", "model_manager.py"):
        source = (PY / name).read_text()
        assert "text_mode" not in source, name
        assert "_text_mode" not in source, name
        assert "textlm" not in source, name


def test_no_text_library_cache_classes_are_special_cased():
    for name in ("apc_manager.py", "kernels/cache_restore.py", "blocks/kv.py"):
        source = (PY / name).read_text()
        assert "mlx_lm.models.cache" not in source, name
        assert (
            "LmArraysCache" not in source
            and "LmKVCache" not in source
            and "LmBatchKVCache" not in source
        ), name


def test_mlx_vlm_is_a_core_dependency_and_the_text_library_stays():
    project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    core = {
        dep.split(">")[0].split("=")[0].split("[")[0].strip()
        for dep in project["dependencies"]
    }
    assert "mlx-vlm" in core
    # tokenizer wrapper, chat templates, sampler helpers, LoRA tuner
    assert "mlx-lm" in core
    assert not any(
        dep.startswith("mlx-vlm") for dep in project["optional-dependencies"]["vision"]
    )


def test_a_type_only_the_text_library_implements_is_refused_with_one_message():
    import pytest

    pytest.importorskip("mlx_lm")
    pytest.importorskip("mlx_vlm")
    from yunshu_engine.checkpoint_kind import mlx_lm_only_refusal

    why = mlx_lm_only_refusal({"model_type": "gptj"})
    assert why is not None and "gptj" in why and "implemented only in mlx-lm" in why
    # mlx-vlm has a class for it (this helper only explains a miss)
    assert mlx_lm_only_refusal({"model_type": "qwen2"}) is None
    assert mlx_lm_only_refusal({"model_type": "no_such_family_xyz"}) is None
    assert mlx_lm_only_refusal({}) is None


def test_a_vlm_package_without_a_model_class_is_refused_with_a_message():
    """mlx-vlm's mistral4 package holds only a language module: a stand-alone checkpoint of that type refused at load, not an AttributeError."""
    import types

    from yunshu_engine.checkpoint_kind import incomplete_vlm_class_refusal

    why = incomplete_vlm_class_refusal(
        {"model_type": "mistral4"},
        types.SimpleNamespace(__name__="mlx_vlm.models.mistral4"),
    )
    assert "mistral4" in why and "language module" in why and "not supported" in why
