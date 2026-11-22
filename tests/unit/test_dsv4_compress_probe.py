from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts/research"))
import dsv4_compress_probe as p  # noqa: E402


def test_compare_taps_joins_sequence_taps_and_takes_the_last_pool():
    a = mx.arange(8, dtype=mx.float32).reshape(1, 1, 4, 2)
    cold = {"L2:sdpa_out:seq2": [a], "L2:attn:pool": [mx.ones((1, 3, 2))]}
    cut = {
        "L2:sdpa_out:seq2": [a[:, :, :1], a[:, :, 1:]],
        "L2:attn:pool": [mx.zeros((1, 1, 2)), mx.ones((1, 3, 2))],
    }
    assert all(p.compare_taps(cold, cut).values())
    cut["L2:sdpa_out:seq2"][1] = cut["L2:sdpa_out:seq2"][1] + 1e-3
    assert p.compare_taps(cold, cut) == {
        "L2:sdpa_out:seq2": False,
        "L2:attn:pool": True,
    }
