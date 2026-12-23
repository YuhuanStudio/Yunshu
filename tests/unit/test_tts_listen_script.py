"""The listening check's cases are well formed (the run itself needs a GPU)."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "research" / "tts_listen.py"


def test_each_case_has_a_voice_a_text_and_a_checkable_answer():
    spec = importlib.util.spec_from_file_location("tts_listen", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for voice, _language, text, want in mod.CASES:
        assert re.match(r"[a-z][fm]_", voice) and text
        re.compile(want)


def test_the_encoder_workspace_probe_names_its_shapes():
    path = SCRIPT.with_name("encoder_workspace.py")
    spec = importlib.util.spec_from_file_location("encoder_workspace", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.SHAPES and max(mod.LENGTHS) == 512
