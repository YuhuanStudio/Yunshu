"""Model-type classification asks the installed libraries' own remap tables, not a copied subset."""

from __future__ import annotations

import pytest

pytest.importorskip("mlx_vlm")

from yunshu_engine.arch.formats import engine_kind  # noqa: E402


def test_a_type_only_mlx_vlm_renames_resolves_to_its_package():
    import importlib

    assert engine_kind.remap("cohere2_vision") == "aya_vision"
    importlib.import_module(f"mlx_vlm.models.{engine_kind.remap('cohere2_vision')}")
    # the copy never knew it
    assert "cohere2_vision" not in engine_kind.MODEL_TYPE_REMAP


def test_the_copied_table_still_answers_and_unknown_types_pass_through():
    assert engine_kind.remap("kimi_k2") == "deepseek_v3"
    assert engine_kind.remap("no_such_type") == "no_such_type"
