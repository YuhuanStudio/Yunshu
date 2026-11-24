import importlib.util

from tests.support.harness_path import harness_path


def test_gbs():
    p = harness_path("rowcost_lane_rows.py")
    spec = importlib.util.spec_from_file_location("rc", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.gbs(1_000_000, 1.0) == 1.0
    assert m.ROWS[0] == 1
