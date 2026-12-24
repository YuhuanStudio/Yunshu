"""The OCR check sends one picture and fails on think tags in the text."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def test_form_and_verdict():
    path = Path(__file__).resolve().parents[2] / "scripts/research/ocr_route_check.py"
    spec = importlib.util.spec_from_file_location("ocr_route_check", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert b'name="file"' in mod.form()
    assert mod.verdict("BANANA 42") and not mod.verdict("<think>banana</think>")
    assert not mod.verdict("")
