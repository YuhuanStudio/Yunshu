"""Admission discovers the installed external-PLE view of the tiny checkpoint."""

import json
import os
from pathlib import Path

import pytest

from yunshu_engine.memory_admission import plan_load, sibling_view
from yunshu_verify import paths


def test_real_tiny_flashnext_ple_view_is_suggested():
    root = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY)) / "tiny"
    model = root / "flashnext"
    view = root / "flashnext-ple-ssd"
    if not (model / "config.json").is_file() or not (view / "config.json").is_file():
        pytest.skip("tiny Flash-Next and its PLE view are not installed")
    assert sibling_view(model) == view
    cfg = json.loads((view / "config.json").read_text())
    manifest = view / cfg["text_config"]["ple_storage"]["manifest"]
    assert manifest.is_file()
    error = plan_load(1, 2, 0, model_path=model).error
    assert error and view.name in error
