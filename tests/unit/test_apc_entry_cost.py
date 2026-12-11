import importlib.util
from pathlib import Path

import pytest

_p = Path(__file__).resolve().parents[2] / "scripts/research/apc_entry_cost.py"
_s = importlib.util.spec_from_file_location("apc_entry_cost", _p)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)


def test_median_and_empty_fail_closed():
    assert m.median_ms([0.001, 0.003, 0.002]) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        m.median_ms([])


def test_slope_is_microseconds_per_entry():
    # 10 ms at 10 entries, 20 ms at 110 entries: 10 ms over 100 entries = 100 us per entry
    assert m.slope_us_per_entry({10: 10.0, 110: 20.0}) == pytest.approx(100.0)
    with pytest.raises(ValueError):
        m.slope_us_per_entry({10: 1.0})
