"""A text checkpoint the engine cannot serve is refused at load with the reason, never loaded and failed per request."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from yunshu_engine import engine_load  # noqa: E402


def _dir(tmp_path, model_type):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    return tmp_path


def test_an_architecture_only_mlx_lm_implements_is_refused_with_the_reason(tmp_path):
    with pytest.raises(RuntimeError, match=r"only in mlx-lm.*mlx-vlm only"):
        engine_load.refuse_mlx_lm_only(_dir(tmp_path, "an_mlx_lm_only_arch"))


def test_architectures_mlx_vlm_implements_pass(tmp_path):
    engine_load.refuse_mlx_lm_only(_dir(tmp_path, "llama"))
    # remapped to llama by the libraries' own tables
    engine_load.refuse_mlx_lm_only(_dir(tmp_path, "mistral"))
    # no config: the loader names that itself
    engine_load.refuse_mlx_lm_only(tmp_path / "missing")
