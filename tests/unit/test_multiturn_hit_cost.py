"""The pure part of scripts/research/multiturn_hit_cost.py (conversation builder and cost arithmetic): no server."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))

import multiturn_hit_cost as mh  # noqa: E402


def test_turn_j_carries_every_earlier_pair_and_ends_on_a_user_message():
    conv = mh.conversation(3, 4)
    msgs = mh.messages_for(conv, 3)
    assert [m["role"] for m in msgs] == [
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    assert msgs[0]["content"] == conv[0][0] and msgs[-1]["content"] == conv[2][0]


def test_each_request_extends_the_previous_one_so_its_prefix_is_a_hit_candidate():
    conv = mh.conversation(4, 6)
    for j in range(1, 4):
        short, long = mh.messages_for(conv, j), mh.messages_for(conv, j + 1)
        # the earlier request's last user message is now followed by its assistant turn
        assert long[: len(short) - 1] == short[:-1]
        assert long[len(short) - 1] == short[-1]


def test_replay_mode_uses_the_servers_reply_not_the_synthetic_one():
    conv = mh.conversation(3, 4)
    msgs = mh.messages_for(conv, 3, replies=["R0", "R1", "R2"])
    assert [m["content"] for m in msgs if m["role"] == "assistant"] == ["R0", "R1"]


def test_texts_never_repeat_across_turns():
    conv = mh.conversation(3, 5)
    words = [w for u, a in conv for w in (u + " " + a).split()]
    assert len(words) == len(set(words))


def test_extra_is_what_a_hit_repeats_beyond_the_new_turn():
    usages = [
        {"prompt_tokens": 1000, "cached_tokens": 0},
        {
            "prompt_tokens": 2000,
            "cached_tokens": 1000,
        },  # restored the whole previous prompt: nothing repeated
        {
            "prompt_tokens": 3000,
            "cached_tokens": 1536,
        },  # restored from an earlier checkpoint: 464 repeated
    ]
    r = mh.rows(usages)
    assert [x["new"] for x in r] == [1000, 1000, 1000]
    assert [x["extra"] for x in r] == [0, 0, 464]


def test_compare_reports_the_extra_tokens_and_ms_of_cand_over_base():
    base = mh.rows(
        [
            {"prompt_tokens": 1000, "cached_tokens": 0},
            {"prompt_tokens": 2000, "cached_tokens": 1000},
        ]
    )
    cand = mh.rows(
        [
            {"prompt_tokens": 1000, "cached_tokens": 0},
            {"prompt_tokens": 2000, "cached_tokens": 512},
        ]
    )
    out = mh.compare(base, cand, 0.5)
    assert out == [
        {
            "turn": 2,
            "prompt": 2000,
            "base_cached": 1000,
            "cand_cached": 512,
            "extra_tokens": 488,
            "extra_ms": 244.0,
        }
    ]
