"""Replay uses the real APC manager with simulated checkpoint bytes."""

import importlib.util
import sys
from pathlib import Path

path = Path(__file__).resolve().parents[2] / "scripts/research/apc_agents_replay.py"
spec = importlib.util.spec_from_file_location("apc_agents_replay", path)
replay = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = replay
spec.loader.exec_module(replay)


def test_synthetic_workloads_have_main_and_finite_agents():
    for burst in (False, True):
        trace = replay.synthetic(burst)
        main = [t for t in trace if t.conversation == 0]
        assert len(main) == 60
        assert (main[0].prompt_length, main[-1].prompt_length) == (60_000, 200_000)
        assert {t.conversation for t in trace} == set(range(17))
        assert all(5_000 <= t.prompt_length <= 40_000 for t in trace if t.conversation)
        assert trace == sorted(trace, key=lambda t: t.time)


def test_replay_pressure_changes_the_actual_victim():
    turns = [
        replay.Turn(0, 0, 100, 1),
        replay.Turn(1, 1, 20, 1),
        replay.Turn(2, 2, 20, 1),
        replay.Turn(3, 0, 110, 1),
    ]
    # Real guard sheds the shortest protected tip; LRU sheds the older main tip.
    real = replay.run(turns, 130, 1, "real")
    lru = replay.run(turns, 130, 1, "lru")
    assert real[-1]["restored"] == 100
    assert lru[-1]["restored"] == 0
    assert real[-1]["possible"] == 100


def test_log_grouping_is_explicitly_approximate_and_skips_missing_hashes(tmp_path):
    import json

    path = tmp_path / "log.jsonl"
    rows = [
        {
            "t_start": 3,
            "prompt_tokens": 5000,
            "completion_tokens": 5,
            "prefix_hash": {"4096": "a"},
            "text": "secret",
        },
        {
            "t_start": 4,
            "prompt_tokens": 6000,
            "completion_tokens": 5,
            "prefix_hash": {"4096": "a"},
        },
        {
            "t_start": 2,
            "prompt_tokens": 5000,
            "completion_tokens": 5,
            "prefix_hash": {"4096": "b"},
        },
        {
            "t_start": 1,
            "prompt_tokens": 3000,
            "completion_tokens": 5,
            "prefix_hash": None,
        },
    ]
    path.write_text("\n".join(map(json.dumps, rows)))
    trace, info = replay.log_trace(path)
    assert [t.conversation for t in trace] == [1, 0, 0]
    assert info["accepted"] == 3
    assert "unknown" in info["grouping"]
    assert "secret" not in repr((trace, info))


def test_all_protected_comparison_uses_lru_fallback():
    turns = [
        replay.Turn(0, 0, 100, 1),
        replay.Turn(1, 1, 20, 1),
        replay.Turn(2, 2, 20, 1),
        replay.Turn(3, 0, 110, 1),
    ]
    assert replay.run(turns, 130, 1, "active")[-1]["restored"] == 0
