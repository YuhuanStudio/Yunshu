"""Seed + LRU residency policy: profile persistence, checkpoint fingerprint, online folds (numpy only, no MLX)."""

import numpy as np

from yunshu_engine import expert_policy as ep


def _model(tmp_path, size=10, cfg=b"{}"):
    m = tmp_path / "m"
    m.mkdir(exist_ok=True)
    (m / "a.safetensors").write_bytes(b"x" * size)
    (m / "config.json").write_bytes(cfg)
    return m


def test_seed_order_is_most_used_first_and_skips_unused():
    assert ep.seed_order(np.array([0, 5, 1, 9, 0.0])) == [3, 1, 2]


def test_a_changed_checkpoint_never_reads_another_profile(tmp_path):
    home = tmp_path / "h"
    m = _model(tmp_path)
    ep.save_learned_profile(m, {0: np.arange(4.0)}, home)
    assert ep.load_profile(m, home) is not None
    _model(tmp_path, size=11)  # a shard changed size
    assert ep.load_profile(m, home) is None
    m = _model(tmp_path, size=10)
    assert ep.load_profile(m, home) is not None
    _model(tmp_path, cfg=b'{"a":1}')  # config changed
    assert ep.load_profile(m, home) is None


def test_traffic_concentration_sets_slots_per_layer():
    counts = {0: np.array([100, 1, 1, 1, 1, 1, 1, 1.0]), 1: np.ones(8)}
    got = ep.layer_slots(counts, [0, 1], {0: 8, 1: 8}, {0: 1, 1: 1}, 8)
    assert sum(got.values()) == 8 and got[1] > got[0]


class _Clock:
    t = 0.0

    def __call__(self):
        return self.t


def test_online_fold_counts_each_pick_once_and_persists(tmp_path):
    home, m, clock = tmp_path / "h", _model(tmp_path), _Clock()
    on = ep.OnlineProfile(m, home, interval_s=60, clock=clock)
    assert not on.due()
    clock.t = 61
    assert on.due()
    counts = {0: np.array([4.0, 0, 0, 0])}
    assert on.fold(counts) is not None and not on.due()
    assert ep.load_profile(m, home)[0].tolist() == [4, 0, 0, 0]
    assert on.fold(counts) is None  # nothing new: no write, no double count
    # cumulative session counts grew by [0, 2, 0, 0]
    counts = {0: np.array([4.0, 2, 0, 0])}
    on.fold(counts)
    got = ep.load_profile(m, home)[0]
    # history plus the new picks: every pick counts once, the old ones keep their weight
    assert got.tolist() == [4, 2, 0, 0]
    assert on.saves == 2


def test_a_second_engine_seeds_from_what_the_first_learned(tmp_path):
    home, m = tmp_path / "h", _model(tmp_path)
    ep.OnlineProfile(m, home).fold({0: np.array([0, 0, 7.0, 3.0])})
    assert ep.seed_order(ep.load_profile(m, home)[0])[:2] == [2, 3]


def test_a_small_fold_barely_moves_a_large_history_and_the_horizon_fades_old_use(
    tmp_path,
):
    home, m = tmp_path / "h", _model(tmp_path)
    on = ep.OnlineProfile(m, home)
    big = np.array([5000.0, 3000, 1000, 1000])
    on.fold({0: big})
    # six periodic folds of a 3-pick burst on expert 3 must not erase the history
    for i in range(1, 7):
        on.fold({0: big + np.array([0, 0, 0, 0.5]) * i * 2})
    got = ep.load_profile(m, home)[0]
    assert got[0] > 4990 and got[3] == 1006
    merged = ep.accumulate_counts(
        {0: np.array([600.0, 400])}, {0: np.array([800.0, 200])}, horizon=1000.0
    )
    assert merged[0].tolist() == [700.0, 300.0] and abs(merged[0].sum() - 1000.0) < 1e-9
