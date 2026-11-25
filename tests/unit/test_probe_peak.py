"""CPU-only tests for scripts/research/probe_peak.py: pure helpers only (no MLX, no GPU).

The timing loop is driven by a fake op and a fake clock; the schema is checked on synthetic reports.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tests.support.harness_path import use_harness

ROOT = Path(__file__).resolve().parents[2]
use_harness()

import probe_peak as pp  # noqa: E402


def test_module_does_not_import_mlx():
    # the helpers and their tests must run on a machine with no GPU stack: a fresh interpreter imports the
    # module and no mlx module may be loaded afterwards
    import subprocess
    import sys

    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import probe_peak; "
        "bad = sorted(m for m in sys.modules if m == 'mlx' or m.startswith('mlx.')); "
        "print(bad); sys.exit(1 if bad else 0)"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code, str(Path(pp.__file__).parent)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, out.stdout + out.stderr


def test_stats_odd_and_even_median():
    s = pp.stats([3.0, 1.0, 2.0])
    assert s["median"] == 2.0 and s["min"] == 1.0 and s["max"] == 3.0 and s["n"] == 3
    assert s["spread_pct"] == pytest.approx((3 - 1) / 2 * 100)
    e = pp.stats([1.0, 2.0, 3.0, 4.0])
    assert e["median"] == 2.5


@pytest.mark.parametrize(
    "bad", [[], [1.0, 0.0], [1.0, -2.0], [1.0, float("nan")], [float("inf")]]
)
def test_stats_rejects_bad_samples(bad):
    with pytest.raises(ValueError):
        pp.stats(bad)


def test_time_loop_warmup_untimed_and_iters_timed():
    calls = {"op": 0, "eval": 0}
    ticks = iter(range(0, 1000))
    clock_vals = []

    def clock():
        v = next(ticks) * 0.5  # each clock read advances 0.5 s
        clock_vals.append(v)
        return v

    def op():
        calls["op"] += 1
        return calls["op"]

    def ev(_):
        calls["eval"] += 1

    durs = pp.time_loop(op, ev, warmup=2, iters=3, clock=clock)
    assert calls == {"op": 5, "eval": 5}  # 2 warm-up + 3 timed, eval every iteration
    assert len(durs) == 3
    assert all(
        d == pytest.approx(0.5) for d in durs
    )  # only timed iterations read the clock


def test_time_loop_rejects_zero_iters():
    with pytest.raises(ValueError):
        pp.time_loop(lambda: 1, lambda _: None, warmup=0, iters=0, clock=lambda: 0.0)


def test_rate_and_non_positive_duration():
    assert pp.rate(1e9, [0.5, 0.25]) == [2e9, 4e9]
    with pytest.raises(ValueError):
        pp.rate(1.0, [0.0])


def _result(name="bw", median=10.0, values=(9.0, 10.0, 11.0)):
    return pp.make_result(name, "GB/s", list(values))


def test_make_report_schema_roundtrip(tmp_path):
    rep = pp.make_report(
        [_result("a"), _result("b", values=(1.0, 2.0, 3.0))],
        mlx_version="0.0.0",
        chip="Apple M5 Max",
        date="2026-11-03",
    )
    assert rep["label"] == "measured peak on this machine (M5 Max)"
    assert rep["results"][0]["spread_pct"] == pytest.approx((11 - 9) / 10 * 100)
    p = tmp_path / "peak.json"
    p.write_text(json.dumps(rep))
    back = json.loads(p.read_text())
    pp.validate_report(back)


def _good():
    return pp.make_report(
        [_result("a")], mlx_version="0.0.0", chip="c", date="2026-11-03"
    )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.pop("mlx_version"),
        lambda r: r.pop("chip"),
        lambda r: r.__setitem__("label", "spec sheet"),
        lambda r: r.__setitem__("results", []),
        lambda r: r["results"][0].pop("spread_pct"),
        lambda r: r["results"][0].__setitem__("n", 5),
        lambda r: r["results"][0].__setitem__("median", 99.0),  # outside [min, max]
        lambda r: r["results"].append(copy.deepcopy(r["results"][0])),  # duplicate name
    ],
)
def test_validate_rejects_broken_reports(mutate):
    rep = _good()
    mutate(rep)
    with pytest.raises(ValueError):
        pp.validate_report(rep)


def test_chip_falls_back_to_unknown(monkeypatch):
    def boom(*a, **k):
        raise OSError("no sysctl")

    monkeypatch.setattr(pp.subprocess, "run", boom)
    assert pp._chip() == "unknown"


def test_percentile_linear_interpolation():
    s = [1.0, 2.0, 3.0, 4.0]
    assert pp.percentile(s, 0.0) == 1.0 and pp.percentile(s, 1.0) == 4.0
    assert pp.percentile(s, 0.5) == pytest.approx(2.5)
    assert pp.percentile([7.0], 0.9) == 7.0
    with pytest.raises(ValueError):
        pp.percentile([], 0.5)


def test_robust_stats_ignore_low_outliers_and_report_p10_p90():
    # 10 fast samples and 2 interference dips: the top-half median is the sustained rate
    vals = [100.0] * 10 + [40.0, 45.0]
    rs = pp.robust_stats(vals)
    assert rs["top_half_median"] == pytest.approx(100.0)
    # sorted: 40, 45, 100 x10; p10 at position 1.1 -> 45 + 0.1 * (100 - 45)
    assert rs["p10"] == pytest.approx(50.5)
    assert rs["p90"] == pytest.approx(100.0)
    assert rs["spread_p10_p90_pct"] == pytest.approx(
        (rs["p90"] - rs["p10"]) / pp.stats(vals)["median"] * 100
    )


def test_make_robust_result_names_its_statistic():
    r = pp.make_robust_result("qgemv_w4g64_M1", "GB/s", [10.0, 11.0, 12.0, 13.0])
    assert r["stable_stat"] == "top_half_median"
    assert r["stable"] == pytest.approx(pp.statistics.median([12.0, 13.0]))
    assert r["median"] == pytest.approx(11.5)
    pp.validate_report(pp.make_report([r], "0.0.0", "c", "2026-11-03"))


def test_interleaved_times_round_robin_order_and_warmup():
    order = []
    ops = {
        "a": lambda: order.append("a") or "a",
        "b": lambda: order.append("b") or "b",
    }
    ticks = iter(range(0, 1000))
    clock = lambda: next(ticks) * 0.25  # noqa: E731  (each read advances 0.25 s)
    out = pp.interleaved_times(
        ops, lambda _: None, warm_rounds=2, rounds=3, clock=clock
    )
    # 2 untimed warm-up rounds then 3 timed rounds, always a before b
    assert order == ["a", "b"] * 5
    assert set(out) == {"a", "b"}
    assert all(len(v) == 3 for v in out.values())
    assert all(d == pytest.approx(0.25) for v in out.values() for d in v)


def test_interleaved_times_rejects_zero_rounds():
    with pytest.raises(ValueError):
        pp.interleaved_times({"a": lambda: 1}, lambda _: None, 0, 0, clock=lambda: 0.0)
