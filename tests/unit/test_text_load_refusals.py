"""A text checkpoint the engine cannot serve is refused at load with the reason, never loaded and failed per request."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from yunshu_engine.round_driver import textlm  # noqa: E402


def _dir(tmp_path, model_type):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    return tmp_path


def test_an_architecture_only_mlx_lm_implements_is_refused_with_the_reason(tmp_path):
    with pytest.raises(RuntimeError, match=r"only in mlx-lm.*mlx-vlm only"):
        textlm.refuse_mlx_lm_only(_dir(tmp_path, "an_mlx_lm_only_arch"))


def test_architectures_mlx_vlm_implements_pass(tmp_path):
    textlm.refuse_mlx_lm_only(_dir(tmp_path, "llama"))
    textlm.refuse_mlx_lm_only(_dir(tmp_path, "mistral"))  # remapped to llama by the libraries' own tables
    textlm.refuse_mlx_lm_only(tmp_path / "missing")  # no config: the loader names that itself


def test_a_model_without_a_token_embedding_is_refused_at_load():
    model = SimpleNamespace(layers=[object()], model=SimpleNamespace(layers=[object()]))
    with pytest.raises(ValueError, match="no token embedding"):
        textlm.TextModelAdapter(model)
