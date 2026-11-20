"""M18 / M19: baselines, two-run regression rule, CUSUM and the bisect search (CPU only)."""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import trend  # noqa: E402

HIST = [80.0, 80.4, 79.8, 80.1, 80.2, 79.9, 80.0]


def test_baseline_median_mad():
    b = trend.baseline([1, 2, 3, 4, 100])
    assert b["median"] == 3 and b["mad"] == 1 and b["n"] == 5


def test_one_outlier_is_a_watch_two_consecutive_are_a_regression():
    assert trend.regression(HIST, [80.1, 70.0], tol=1.0)["status"] == "WATCH"
    assert trend.regression(HIST, [70.0, 80.1], tol=1.0)["status"] == "OK"  # recovered
    assert trend.regression(HIST, [70.0, 71.0], tol=1.0)["status"] == "REGRESSION"
    assert (
        trend.regression(HIST, [90.0, 91.0], tol=1.0)["status"] == "OK"
    )  # faster is not a regression
    assert (
        trend.regression(HIST, [90.0, 91.0], tol=1.0, higher_is_worse=True)["status"]
        == "REGRESSION"
    )
    assert trend.regression(HIST[:3], [1.0, 1.0], tol=1.0)["status"] == "INSUFFICIENT"


def test_tolerance_floor_beats_a_tiny_mad():
    assert (
        trend.regression([80.0] * 6, [79.0, 79.0], tol=2.0)["status"] == "OK"
    )  # mad 0, the 1 below is inside tol 2


def test_cusum_finds_a_slow_drift_the_per_run_rule_misses():
    drift = [80.0 - 0.3 * i for i in range(30)]
    assert trend.regression(HIST, drift[:3], tol=2.0)["status"] == "OK"
    i = trend.cusum(drift, target=80.0, slack=0.2, threshold=3.0)
    assert i is not None and i < 15
    assert trend.cusum([80.0] * 30, 80.0, 0.2, 3.0) is None


@pytest.mark.parametrize("n", [1, 2, 7, 16, 33])
@pytest.mark.parametrize("pos", [0, 3, 12])
def test_bisect_finds_the_first_bad_in_log_n_probes(n, pos):
    commits = [f"c{i}" for i in range(n)]
    first = min(pos, n - 1)
    seen = []

    def probe(c):
        seen.append(c)
        return int(c[1:]) >= first

    got, log = trend.bisect_first_bad(commits, probe)
    assert (
        got == commits[first]
        and len(log) <= math.ceil(math.log2(n)) + 1
        and len(seen) == len(log)
    )


def test_a_probe_that_raises_stops_the_search():
    def probe(c):
        raise RuntimeError("INFRA")

    with pytest.raises(RuntimeError):
        trend.bisect_first_bad(["a", "b", "c"], probe)


def _rows(shas, mean=1.0):
    return [{"cls": "L", "sha": s, "mean_abs": mean, "max_abs": 5.0} for s in shas]


def test_layerdiff_names_the_first_diverging_layer_and_fails_closed():
    from yunshu_verify import layerdiff

    assert layerdiff.first_divergence(_rows("abc"), _rows("abc"))["ok"]
    r = layerdiff.first_divergence(
        _rows("abcd"), _rows("abXd")
    )  # negative control: layer 2 differs, later layers differing again do not move it
    assert not r["ok"] and r["first"] == 2 and r["noise_level"]
    big = layerdiff.first_divergence(
        _rows("ab"),
        [*_rows("a"), {"cls": "L", "sha": "z", "mean_abs": 2.0, "max_abs": 9.0}],
    )
    assert big["first"] == 1 and not big["noise_level"]
    assert layerdiff.first_divergence(_rows("abc"), _rows("ab"))["first"] == 2
    with pytest.raises(ValueError):
        layerdiff.first_divergence([], _rows("a"))
