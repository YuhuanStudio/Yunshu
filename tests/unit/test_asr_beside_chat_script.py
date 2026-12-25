import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "asr_beside_chat",
    Path(__file__).parents[2] / "scripts/research/asr_beside_chat.py",
)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def test_kept_is_a_percentage_and_needs_a_chat():
    assert probe.kept(200.0, 100.0) == 50.0
    with pytest.raises(RuntimeError):
        probe.kept(0.0, 1.0)
