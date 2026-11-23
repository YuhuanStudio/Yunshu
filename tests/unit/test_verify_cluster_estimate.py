"""Cluster-robust residency interval: simulated coverage and the statistics around it (no server, no mlx)."""

from __future__ import annotations

import random

from yunshu_verify import pairedspeed as ps

N_EXPERIMENTS = 400
RESIDENCIES = 4
PAIRS = 10


def simulate_aa(rng: random.Random) -> list[list[float]]:
    """Deltas (percent) of an A/A run: each residency has a load-order bias, a between-process offset and per-pair noise."""
    parts = []
    for k in range(RESIDENCIES):
        bias = 1.5 if k % 2 == 0 else -1.5
        process = bias + rng.gauss(0.0, 0.6)
        parts.append([process + rng.gauss(0.0, 3.0) for _ in range(PAIRS)])
    return parts


def test_cluster_ci_covers_zero_in_at_least_90_percent_of_aa_runs():
    rng = random.Random(20261123)
    covered = 0
    for _ in range(N_EXPERIMENTS):
        est = ps.cluster_estimate(simulate_aa(rng))
        lo, hi = est["ci"]
        if lo <= 0.0 <= hi:
            covered += 1
    assert covered >= 0.9 * N_EXPERIMENTS, covered


def test_t_crit_matches_the_student_table():
    assert ps.t_crit(0.95, 3) == 3.182
    assert ps.t_crit(0.99, 3) == 5.841


def test_t_crit_beyond_the_table_is_the_normal_quantile():
    beyond = len(ps.T_CRIT[0.95]) + 1
    assert ps.t_crit(0.95, beyond) == 1.96
    assert ps.t_crit(0.99, len(ps.T_CRIT[0.99]) + 1) == 2.576


def test_odd_residency_count_keeps_four_clusters():
    residency = [r for r in range(5) for _ in range(ps.RES_MIN)]
    groups = ps.split_residencies(
        [100.0] * len(residency), [101.0] * len(residency), residency
    )
    assert groups is not None
    assert len(groups) == 4


def test_flat_decode_run_over_four_residencies_is_ok():
    residency = [0] * 6 + [1] * 6 + [2] * 6 + [3] * 6
    base = [100.0] * len(residency)
    cand = [100.0] * len(residency)
    row = ps.summarize(ps.Workload("decode", 0, 60), base, cand, residency=residency)
    assert row["verdict"] == "ok"
    assert row["residency_pairs"] == [6, 6, 6, 6]
    assert "between_sd_pct" in row


def test_ci_half_width_is_t_times_sd_over_root_k():
    parts = [[0.0, 2.0], [4.0, 6.0], [1.0, 3.0], [7.0, 9.0]]
    est = ps.cluster_estimate(parts)
    meds = [1.0, 5.0, 2.0, 8.0]
    mean = sum(meds) / 4
    sd = (sum((m - mean) ** 2 for m in meds) / 3) ** 0.5
    half = ps.t_crit(0.95, 3) * sd / 4**0.5
    assert abs(est["ci"][0] - (mean - half)) < 1e-9
    assert abs(est["ci"][1] - (mean + half)) < 1e-9
