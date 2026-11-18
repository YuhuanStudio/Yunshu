"""The pure part of scripts/research/split_breakpoints.py (the grid-only rule's breakpoint probe): no server."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))

import split_breakpoints as sb  # noqa: E402


def d(text="a", lp=((" a", -0.5, ()),), n=100):
    return {"text": text, "lp": list(lp), "prompt_tokens": n}


def test_the_prompt_text_is_the_same_whatever_block_carries_the_marker():
    parts = sb.blocks(4, 5)
    bodies = [sb.body(parts, m) for m in (None, 0, 1, 2)]
    texts = [[p["text"] for p in b["messages"][0]["content"]] for b in bodies]
    assert all(t == texts[0] for t in texts)
    marked = [
        [
            i
            for i, p in enumerate(b["messages"][0]["content"])
            if "prompt_cache_breakpoint" in p
        ]
        for b in bodies
    ]
    assert marked == [[], [0], [1], [2]]


def test_identical_digests_pass():
    assert sb.compare({"none": d(), "early": d(), "mid": d(), "late": d()}) == []


def test_a_logprob_difference_with_equal_tokens_is_reported():
    bad = sb.compare({"none": d(), "mid": d(lp=((" a", -0.51, ()),))})
    assert len(bad) == 1 and "mid" in bad[0] and "logprobs differ" in bad[0]


def test_a_different_prompt_is_a_harness_failure_not_a_pass():
    bad = sb.compare({"none": d(), "late": d(n=101)})
    assert len(bad) == 1 and "not the same prompt" in bad[0]


def test_no_logprobs_fails():
    assert sb.compare({"none": d(lp=()), "late": d(lp=())}) == ["no logprobs returned"]
