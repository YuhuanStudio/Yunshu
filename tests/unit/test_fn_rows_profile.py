import cProfile
import importlib.util
import pstats
from pathlib import Path

_p = Path(__file__).resolve().parents[2] / "scripts/research/fn_rows_profile.py"
_s = importlib.util.spec_from_file_location("fn_rows_profile", _p)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)


def test_mean_of_empty_is_zero():
    assert m.mean([]) == 0.0 and m.mean([1.0, 3.0]) == 2.0


def test_top_rows_ranks_by_self_time():
    pr = cProfile.Profile()
    pr.enable()
    sum(i * i for i in range(20000))
    pr.disable()
    rows = m.top_rows(pstats.Stats(pr), 2, n=3)
    assert rows and rows[0]["self_ms_per_step"] >= rows[-1]["self_ms_per_step"]
