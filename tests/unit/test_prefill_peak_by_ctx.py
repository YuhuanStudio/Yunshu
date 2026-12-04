from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "prefill_peak_by_ctx",
    Path(__file__).parents[2] / "scripts/research/prefill_peak_by_ctx.py",
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_slope_is_the_line_through_the_first_and_last_row():
    s, c = m.slope([(1000, 5000), (3000, 9000)])
    assert s == 2.0 and c == 3000.0
