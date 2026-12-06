import importlib.util
import pathlib

spec = importlib.util.spec_from_file_location(
    "mtp_width_cost",
    pathlib.Path(__file__).parents[2] / "scripts/research/mtp_width_cost.py",
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_buckets_median_by_width():
    b = mod.Buckets()
    for total, hc in ((10.0, 2.0), (12.0, 3.0), (11.0, 4.0)):
        b.add_cat("hc_norm", hc)
        b.close_window(2, total)
    b.close_window(3, 14.0)
    m = b.medians()
    assert m[2]["total"] == 11.0 and m[2]["hc_norm"] == 3.0 and m[2]["n"] == 3
    assert m[3]["n"] == 1 and "hc_norm" not in m[3]


def test_omlx_median_table():
    spec2 = importlib.util.spec_from_file_location(
        "omlx_width_cost",
        pathlib.Path(__file__).parents[2] / "scripts/research/omlx_width_cost.py",
    )
    m2 = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(m2)
    assert m2.median_table({2: [3.0, 1.0, 2.0], 1: [5.0]}) == {1: 5.0, 2: 2.0}


def test_depth_trace_summary():
    from collections import Counter

    s2 = importlib.util.spec_from_file_location(
        "mtp_depth_trace",
        pathlib.Path(__file__).parents[2] / "scripts/research/mtp_depth_trace.py",
    )
    m = importlib.util.module_from_spec(s2)
    s2.loader.exec_module(m)
    r = m.summarize([], Counter({1: 3, 3: 1}))
    assert r["calls"] == 4 and r["mean_depth"] == 1.5
