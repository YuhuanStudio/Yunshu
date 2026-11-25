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
    counts = {0: np.array([4.0, 2, 0, 0])}  # cumulative session counts grew by [0, 2, 0, 0]
    on.fold(counts)
    got = ep.load_profile(m, home)[0]
    assert got.tolist() == [1, 1, 0, 0]  # old [4,0,0,0] rescaled to the session's total 2, mixed 1:1 with [0,2,0,0]
    assert on.saves == 2


def test_a_second_engine_seeds_from_what_the_first_learned(tmp_path):
    home, m = tmp_path / "h", _model(tmp_path)
    ep.OnlineProfile(m, home).fold({0: np.array([0, 0, 7.0, 3.0])})
    assert ep.seed_order(ep.load_profile(m, home)[0])[:2] == [2, 3]
