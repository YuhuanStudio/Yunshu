import importlib.util
from pathlib import Path

import pytest

_p = Path(__file__).resolve().parents[2] / "scripts/research/apc_lookup_scale.py"
_s = importlib.util.spec_from_file_location("apc_lookup_scale", _p)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)


def test_median_ms_and_empty_fail_closed():
    assert m.median_ms([0.001, 0.003, 0.002]) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        m.median_ms([])


def test_timed_runs_the_function_reps_times():
    calls = []
    m.timed(lambda: calls.append(1), 4)
    assert len(calls) == 4
