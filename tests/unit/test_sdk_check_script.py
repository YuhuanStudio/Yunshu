"""The real-model SDK check builds readable inputs and names each check once."""

from __future__ import annotations

import base64
import importlib.util
from pathlib import Path


def _mod():
    path = Path(__file__).resolve().parents[2] / "scripts/research/sdk_check.py"
    spec = importlib.util.spec_from_file_location("sdk_check", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_inputs_and_the_check_list():
    mod = _mod()
    from yunshu_gateway.anthropic_documents import pdf_text

    raw = base64.b64decode(mod.pdf())
    assert "banana" in str(pdf_text(raw))
    names = [n for n, _ in mod.checks(None, None, "m")]
    assert len(names) == len(set(names)) and "messages pdf" in names
    assert [n for n, _ in mod.embedding_checks(None, "m")] == [
        "embeddings",
        "chat refused",
    ]
    for name, first in (
        ("Kokoro-82M", "speech default"),
        ("Qwen3-ASR", "transcription"),
        ("Z-Image", "image generation"),
        ("GLM-OCR", "chat refused"),
        ("Qwen3.5", "chat"),
    ):
        assert mod.checks_for(None, None, name)[0][0] == first
