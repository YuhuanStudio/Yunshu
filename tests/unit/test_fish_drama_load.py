"""The texts of scripts/research/fish_drama_load.py are what it says they are."""

import importlib.util
from pathlib import Path

PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "research" / "fish_drama_load.py"
)
spec = importlib.util.spec_from_file_location("fish_drama_load", PATH)
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def test_the_long_text_is_over_a_minute_and_each_station_differs():
    # about 15 characters a second of English speech
    assert len(run.LONG) / 15 > 60
    assert "Station number 12:" in run.LONG and len(set(run.PAIR)) == 2
