"""CPU checks for the speculative round decomposition probe: the log parsers and the medians."""

import sys
from pathlib import Path

from tests.support.harness_path import use_harness

use_harness()
sys.path.insert(0, str(Path(__file__).parents[2] / "scripts" / "research"))

import spec_round_decomp as sd  # noqa: E402

LOG = """
INFO yunshu_engine.round_driver.driver: round driver idle: 146 decode steps (0 pipelined), 14.3 ms in a step
INFO yunshu_engine.gpu_window: GPU window (40 rounds): wall 13.33 ms/round, busy 10.76, idle 2.57, dispatches 1078/round
INFO yunshu_engine.gpu_window: Host time by segment (ms/round): {'dflash.verify': 9.8, 'dflash.prebuild': 3.0}
INFO yunshu_engine.arch.qwen4.flashnext_dflash: Round driver DFlash row: 60 rounds, 2.80 tokens/round, 5.5 nodes/round, 0 copy rounds (0.00 tokens/copy round); 7 next chains queued before the readback; accepted-length histogram [4, 3, 2, 1, 0, 0]
"""


def test_the_log_parsers_read_the_window_segments_steps_and_row_stats():
    got = sd.parse_log(LOG)
    assert got["windows"] == [
        {"rounds": 40, "wall": 13.33, "busy": 10.76, "idle": 2.57}
    ]
    assert got["segments"] == [{"dflash.verify": 9.8, "dflash.prebuild": 3.0}]
    assert got["steps"] == [146]
    assert got["dflash_rows"] == [
        {
            "rounds": 60,
            "tokens_per_round": 2.8,
            "nodes_per_round": 5.5,
            "queued": 7,
            "hist": [4, 3, 2, 1, 0, 0],
        }
    ]


def test_summary_takes_medians_over_streams_and_windows():
    streams = [
        {"decode_tps": 90.0, "ttft_ms": 10.0, "completion_tokens": 256},
        {"decode_tps": 100.0, "ttft_ms": 20.0, "completion_tokens": 256},
        {"decode_tps": 110.0, "ttft_ms": 30.0, "completion_tokens": 256},
    ]
    out = sd.summarize(streams, sd.parse_log(LOG))
    assert out["ttft_ms"] == 20.0
    assert out["decode_tps"] == 100.0 and out["wall_ms_round"] == 13.33
    assert out["segments_ms_round"]["dflash.verify"] == 9.8
    assert out["dflash_nodes_per_round"] == 5.5


def test_prompt_for_builds_math_prose_and_code_prompts_of_the_asked_length():
    import speed_vs_stock as svs

    math = sd.prompt_for(svs, "math", 1, 0)
    assert "quarters" in math[0]["content"] and math != sd.prompt_for(svs, "math", 2, 0)
    short = sd.prompt_for(svs, "prose", 0, 0)[0]["content"]
    long = sd.prompt_for(svs, "prose", 0, 3000)[0]["content"]
    assert len(long) > 3 * len(short)


def test_depth_acceptance_is_the_chance_a_round_lands_at_least_k_drafts():
    rows = [{"hist": [4, 3, 2, 1, 0, 0]}]
    assert sd.depth_acceptance(rows) == [0.6, 0.3, 0.1]
