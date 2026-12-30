"""Size-only replay checks use arithmetic, never MLX arrays."""

import importlib.util
import sys
from pathlib import Path

path = Path(__file__).resolve().parents[2] / "scripts/research/apc_write_replay.py"
spec = importlib.util.spec_from_file_location("apc_write_replay", path)
replay = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = replay
spec.loader.exec_module(replay)


def test_baseline_is_near_the_census_and_reports_its_limits():
    base = replay.replay(4, 8)
    assert abs(base.written_bytes / replay.GIB / replay.CENSUS_GIB - 1) < 0.02
    # This does not assert event identity; the census has 2702 writes.
    assert base.writes == 2382
    assert replay.census_losses() == 35
    assert replay.census_losses(half=True) == 2


def test_eviction_gain_bounds_returns_and_piece_gate_is_not_met():
    for conversations in (3, 6, 8):
        for budget in (1, 4, 16):
            base = replay.replay(budget, conversations)
            gain = replay.replay(budget, conversations, gain_on_evict=True)
            assert gain.written_bytes < base.written_bytes
            assert gain.max_return_gap < replay.GAIN
            assert gain.prefilled_again >= 0 and gain.deferred > 0
            for size in (1024, 2048, 4096):
                pieces = replay.replay(
                    budget, conversations, gain_on_evict=True, piece_tokens=size
                )
                assert 0 < 1 - pieces.written_bytes / gain.written_bytes < 1 / 3


def test_a_bound_by_the_wait_keeps_part_of_the_saving_and_little_of_the_work():
    everything = replay.replay(4, 8)
    tokens = replay.replay(4, 8, gain_on_evict=True)
    wait = replay.replay(4, 8, gain_on_evict=True, evict_gain=1024)
    assert wait.written_bytes < 0.8 * everything.written_bytes
    assert wait.prefilled_again < tokens.prefilled_again / 25
    assert wait.max_return_gap < 1024
