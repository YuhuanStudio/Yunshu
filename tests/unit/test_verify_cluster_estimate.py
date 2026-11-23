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


def test_t_crit_beyond_the_table_is_the_student_quantile_not_the_normal():
    assert abs(ps.t_crit(0.95, 10) - 2.228) < 0.005
    assert abs(ps.t_crit(0.95, 30) - 2.042) < 0.005
    assert abs(ps.t_crit(0.99, 10) - 3.169) < 0.02
    assert ps.t_crit(0.95, 10) > 1.96 + 0.2


def test_split_residencies_keeps_base_first_and_cand_first_pairs_together():
    res = [r for r in (0, 2, 3, 4, 5) for _ in range(6)]  # residency 1 missing
    xs = [1.0] * len(res)
    got = ps.split_residencies(xs, xs, res)
    assert got is not None and len(got) == 4
    kept = [res[g[0]] for g in got]
    assert kept == [2, 3, 4, 5] and all(k % 2 == i % 2 for i, k in enumerate(kept))
