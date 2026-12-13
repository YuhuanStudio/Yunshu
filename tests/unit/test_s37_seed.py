"""SPEC-37 proof script: the helpers (no server, no model)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from yunshu_engine import audio_silence

root = Path(__file__).parents[2] / "scripts/research"
sys.path.insert(0, str(root))
spec = importlib.util.spec_from_file_location("s37_seed", root / "s37_seed.py")
m = importlib.util.module_from_spec(spec)
sys.modules["s37_seed"] = m
spec.loader.exec_module(m)


def test_the_silent_upload_is_silent_and_the_quiet_clips_are_named():
    assert audio_silence.is_silent_bytes(m._silent_wav())
    assert len(m.QUIET) == 5 and all(n.endswith(".wav") for n in m.QUIET)
    assert m.sha("a") == m.sha("a") != m.sha("b")
