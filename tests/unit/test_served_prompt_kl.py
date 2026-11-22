import importlib.util
import math
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "served_prompt_kl",
    Path(__file__).resolve().parents[2] / "scripts/research/served_prompt_kl.py",
)
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


def pos(tid, lp, top):
    return {
        "token_id": tid,
        "logprob": lp,
        "top": [{"token_id": t, "logprob": p} for t, p in top],
    }


def test_identical_arms_have_zero_kl_and_full_agreement():
    p = [pos(1, -0.5, [(1, -0.5), (2, -1.5)])] * 4
    r = m.compare({"a": p}, {"a": p})["all"]
    assert (
        r["mean_kl"] == 0
        and r["top1_agree"] == 1
        and r["max_abs_dlogprob"] == 0
        and r["d_ppl"] == 0
    )


def test_kl_of_two_binary_distributions():
    b = [
        {"token_id": 1, "logprob": math.log(0.5)},
        {"token_id": 2, "logprob": math.log(0.5)},
    ]
    c = [
        {"token_id": 1, "logprob": math.log(0.75)},
        {"token_id": 2, "logprob": math.log(0.25)},
    ]
    want = 0.5 * math.log(0.5 / 0.75) + 0.5 * math.log(0.5 / 0.25)
    assert m.kl_topk(b, c) == pytest.approx(want)


def test_a_changed_token_stream_fails_closed():
    a = {"a": [pos(1, -1, [(1, -1)])]}
    b = {"a": [pos(2, -1, [(2, -1)])]}
    with pytest.raises(SystemExit):
        m.compare(a, b)


def test_malformed_answers_fail_closed():
    with pytest.raises(SystemExit):
        m.parse_scores(None, 5)
    with pytest.raises(SystemExit):
        m.parse_scores([None, {}], 5)
    assert (
        m.parse_scores([None, {"token_id": 1, "logprob": -1.0, "top_logprobs": []}], 5)[
            0
        ]["top"]
        == []
    )
