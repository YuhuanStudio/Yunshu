import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))

from qwen4_spec67_paths import (  # noqa: E402
    MIN_MATCHED,
    compare,
    document,
    flagged,
    next_checkpoints,
)

N = MIN_MATCHED + 8


def reply(n=N, lp=-0.5, margin=3.0):
    return [(f"t{i}", lp, margin, f"r{i}") for i in range(n)]


def test_the_same_reply_is_ok_and_its_drift_is_the_mean_difference():
    got = [(t, lp - 0.01, m, s) for t, lp, m, s in reply()]
    out = compare(reply(), got)
    assert out["status"] == "ok" and out["matched"] == N
    assert abs(out["mean_abs"] - 0.01) < 1e-6
    assert not flagged(out, 0.03) and flagged(out, 0.005)


def test_a_wrong_token_is_a_divergence_even_at_a_tie_that_is_not_the_runner_up():
    cold = reply(margin=0.05)
    other = [*cold[:70], ("zzz", -0.5, 0.05, "r"), *cold[71:]]
    assert compare(cold, other)["status"] == "diverged"
    second = [*cold[:70], ("r70", -0.6, 0.05, "r"), *cold[71:]]
    assert compare(cold, second)["status"] == "ok"
    early = [("r0", -0.6, 0.05, "r"), *cold[1:]]
    out = compare(cold, early)
    assert out["status"] == "inconclusive" and out["matched"] == 0
    assert flagged(out, 1.0)


def test_a_short_reply_is_not_accepted():
    assert compare(reply(), reply()[:10])["status"] == "diverged"
    assert compare(reply(8), reply(8))["status"] == "inconclusive"


def test_the_donor_of_each_checkpoint_is_the_next_longer_one_on_its_tokens():
    files = {
        "a": [1, 2],
        "b": [1, 2, 3],
        "c": [1, 2, 3, 4],
        "d": [9, 9],
        "e": [1, 2, 7],
    }
    donors, ends = next_checkpoints(files)
    assert donors == {"a": "b" if "b" < "e" else "e", "b": "c"}
    assert sorted(ends) == ["c", "d", "e"]


def test_the_document_is_seeded_and_varied():
    assert document("m", 1, 20) == document("m", 1, 20) != document("m", 2, 20)
    assert len(set(document("m", 1, 50).split())) > 25
