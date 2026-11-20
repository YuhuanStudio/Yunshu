"""Continuous identity statistics: zeros on identical captures, exact dlogprob, first divergence, hand KLD, fail-closed inputs.

Pure functions only (no MLX, no GPU).
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_verify import contid  # noqa: E402


def _pos(token_id: int, top: list[tuple[int, float]]) -> dict:
    return {
        "token_id": token_id,
        "logprob": dict(top)[token_id],
        "top_logprobs": [{"token_id": t, "logprob": lp} for t, lp in top],
    }


def _capture() -> list[dict]:
    return [
        _pos(3, [(3, math.log(0.6)), (7, math.log(0.3)), (9, math.log(0.1))]),
        _pos(7, [(7, math.log(0.5)), (3, math.log(0.4)), (1, math.log(0.1))]),
        _pos(1, [(1, math.log(0.9)), (2, math.log(0.1))]),
    ]


def test_identical_captures_are_zero_and_pass():
    ref = _capture()
    res = contid.compare(ref, copy.deepcopy(ref))
    assert res["n"] == 3
    assert res["first_divergence"] is None
    assert res["max_abs_dlogprob"] == 0.0
    assert res["kld_mean"] == pytest.approx(0.0, abs=1e-12)
    assert res["kld_max"] == pytest.approx(0.0, abs=1e-12)
    assert res["top1_agree"] == 1.0
    windows = contid.compare_windows({"w": ref}, {"w": copy.deepcopy(ref)})
    assert contid.judge(windows, max_dlogprob=1e-6, max_kld=1e-6) == []
    assert windows["worst"] == "w"


def test_perturbed_logprob_gives_the_dlogprob_value():
    ref = _capture()
    cand = copy.deepcopy(ref)
    cand[1]["logprob"] = ref[1]["logprob"] - 0.125  # chosen token 7 at position 1
    cand[1]["top_logprobs"][0]["logprob"] = cand[1]["logprob"]
    res = contid.compare(ref, cand)
    assert res["first_divergence"] is None
    assert res["max_abs_dlogprob"] == pytest.approx(0.125)
    assert res["top1_agree"] == 1.0
    reasons = contid.judge(
        contid.compare_windows({"w": ref}, {"w": cand}), max_dlogprob=0.1, max_kld=1.0
    )
    assert len(reasons) == 1
    assert "w" in reasons[0] and "0.125" in reasons[0] and "0.1" in reasons[0]


def test_dlogprob_ignores_positions_with_a_different_token():
    ref = _capture()
    cand = copy.deepcopy(ref)
    cand[2]["token_id"] = 2
    cand[2]["logprob"] = ref[2]["logprob"] - 5.0
    res = contid.compare(ref, cand)
    assert res["first_divergence"] == 2
    assert res["max_abs_dlogprob"] == 0.0
    assert res["top1_agree"] == pytest.approx(2 / 3)


def test_flipped_token_gives_its_first_index():
    ref = _capture()
    cand = copy.deepcopy(ref)
    cand[1]["token_id"] = 3
    cand[2]["token_id"] = 2
    res = contid.compare(ref, cand)
    assert res["first_divergence"] == 1
    reasons = contid.judge(
        contid.compare_windows({"w": ref}, {"w": cand}), max_dlogprob=1.0, max_kld=1e9
    )
    assert any("first divergence at position 1" in r for r in reasons)


def test_length_mismatch_raises_naming_both():
    ref = _capture()
    with pytest.raises(ValueError) as exc:
        contid.compare(ref, ref[:2])
    assert "3" in str(exc.value) and "2" in str(exc.value)


def test_window_set_mismatch_raises():
    ref = _capture()
    with pytest.raises(ValueError):
        contid.compare_windows({"a": ref}, {"b": ref})


def test_kld_matches_hand_value_on_two_tokens():
    p = [0.5, 0.5]
    q = [0.9, 0.1]
    expected = 0.5 * math.log(0.5 / 0.9) + 0.5 * math.log(0.5 / 0.1)
    assert expected == pytest.approx(0.5108256, rel=1e-6)
    ref = [_pos(0, [(0, math.log(p[0])), (1, math.log(p[1]))])]
    cand = [_pos(0, [(0, math.log(q[0])), (1, math.log(q[1]))])]
    res = contid.compare(ref, cand)
    assert res["kld_mean"] == pytest.approx(expected, abs=1e-9)
    assert res["kld_max"] == pytest.approx(expected, abs=1e-9)


def test_kld_over_bound_is_a_reason_and_names_window():
    ref = [_pos(0, [(0, math.log(0.5)), (1, math.log(0.5))])]
    cand = [_pos(0, [(0, math.log(0.9)), (1, math.log(0.1))])]
    reasons = contid.judge(
        contid.compare_windows({"hard": ref}, {"hard": cand}),
        max_dlogprob=10.0,
        max_kld=0.01,
    )
    assert len(reasons) == 1
    assert (
        reasons[0].startswith("hard:") and "KLD" in reasons[0] and "0.01" in reasons[0]
    )


def test_worst_is_the_largest_mean_kld():
    ref = _capture()
    near = copy.deepcopy(ref)
    far = copy.deepcopy(ref)
    far[0]["top_logprobs"] = [
        {"token_id": 3, "logprob": math.log(0.05)},
        {"token_id": 7, "logprob": math.log(0.9)},
    ]
    far[0]["logprob"] = math.log(0.05)
    far[0]["token_id"] = 7
    out = contid.compare_windows({"a": ref, "b": ref}, {"a": near, "b": far})
    assert out["worst"] == "b"
    assert out["a"]["kld_mean"] == pytest.approx(0.0, abs=1e-12)


def test_empty_window_fails_closed():
    reasons = contid.judge(
        contid.compare_windows({"w": []}, {"w": []}), max_dlogprob=1.0, max_kld=1.0
    )
    assert reasons and "empty" in reasons[0]
