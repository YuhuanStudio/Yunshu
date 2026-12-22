import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))

from qwen4_spec67_logits import divergence, limit_of  # noqa: E402


def rec(lp, top, pos=(10, 11, 12)):
    return {
        "pos": np.array(pos),
        "next_lp": np.array(lp, dtype=np.float32),
        "ids": np.array([[t] for t in top]),
    }


def test_divergence_is_per_position_over_the_shared_positions():
    a = rec([-1.0, -2.0, -3.0], [1, 2, 3])
    b = rec([-1.0, -2.5, -3.0], [1, 9, 3], pos=(10, 11, 13))
    out = divergence(a, b)
    assert out["n"] == 2 and out["max"] == 0.5 and out["mean"] == 0.25
    assert out["top1"] == 0.5
    assert divergence(a, rec([0, 0, 0], [1, 2, 3], pos=(1, 2, 3)))["n"] == 0


def test_the_limit_comes_from_the_deployed_restores():
    assert limit_of([{"mean": 0.0}, {"mean": 0.02}]) == 1.5 * 0.02 + 0.001
