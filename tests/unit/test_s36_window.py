"""SPEC-36 window script: cell parsing and the dry path (no server, no GPU)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

root = Path(__file__).parents[2] / "scripts/research"
sys.path.insert(0, str(root))
spec = importlib.util.spec_from_file_location("s36_window", root / "s36_window.py")
m = importlib.util.module_from_spec(spec)
sys.modules["s36_window"] = m
spec.loader.exec_module(m)


def test_cells_parse_and_typos_fail():
    assert m.parse_cell("asr:cohere-2-nano:70s") == ("cohere-2-nano", "70s")
    for bad in (
        "asr:whisper:10s",
        "asr:whisper-small",
        "tts:whisper-small:10s",
        "asr:qwen3-asr:5s",
    ):
        with pytest.raises(ValueError):
            m.parse_cell(bad)


def test_dry_path(capsys):
    assert (
        m.main(
            ["--out", "x", "--work", "y", "--cells", "asr:whisper-small:10s", "--dry"]
        )
        == 0
    )
    assert "whisper-small" in capsys.readouterr().out


def test_arm_names_and_reference():
    class P:
        pass

    arm = m.AsrArm(P(), "qwen3-asr", "70s")
    assert arm.name == "asr:qwen3-asr:70s"
    assert arm.ref.count("quarterly review") == 7
