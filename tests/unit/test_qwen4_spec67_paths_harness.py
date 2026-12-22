import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))

from qwen4_spec67_paths import compare  # noqa: E402

COLD = [("a", -0.1, 3.0), ("b", -0.5, 2.0), ("c", -0.7, 0.05), ("d", -0.2, 5.0)]


def test_the_same_reply_passes():
    assert compare(COLD, [*COLD]) is None
    assert compare(COLD, [("a", -0.15, 3.0), *COLD[1:]]) is None  # within the tolerance


def test_a_moved_logprob_a_wrong_token_or_a_short_reply_fails():
    assert "logprob" in compare(COLD, [("a", -0.5, 3.0), *COLD[1:]])
    assert "token 1" in compare(COLD, [COLD[0], ("z", -0.5, 2.0), *COLD[2:]])
    assert "length" in compare(COLD, COLD[:2])
    assert compare([], COLD) == "no cold reply"


def test_a_divergence_at_a_cold_near_tie_is_the_same_model():
    assert compare(COLD, [*COLD[:2], ("z", -0.7, 0.05), ("y", -3.0, 0.1)]) is None
