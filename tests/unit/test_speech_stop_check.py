"""The arithmetic of scripts/research/speech_stop_check.py."""

import importlib.util
from pathlib import Path

PATH = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "research"
    / "speech_stop_check.py"
)
spec = importlib.util.spec_from_file_location("speech_stop_check", PATH)
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def test_busy_time_is_the_probe_over_its_idle_time():
    assert run.excess([0.5, 0.6, 0.7], [0.1, 0.1, 0.1]) == 500
    assert run.excess([0.05], [0.1]) == 0
