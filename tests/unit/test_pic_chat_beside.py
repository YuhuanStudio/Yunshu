import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "pic_chat_beside",
    Path(__file__).parents[2] / "scripts/research/pic_chat_beside.py",
)
beside = importlib.util.module_from_spec(spec)
spec.loader.exec_module(beside)


def test_longest_and_median_stop_inside_the_window():
    times = [0.0, 0.1, 0.2, 2.2, 2.3, 9.0]
    longest, median = beside.stops(times, 0.15, 2.3)
    assert longest == pytest.approx(2000)
    assert median == pytest.approx(100)
    with pytest.raises(ValueError):
        beside.stops(times, 20, 30)
