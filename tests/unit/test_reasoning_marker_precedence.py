"""A checkpoint's declared reasoning markers win over other tokens in its vocabulary."""

from types import SimpleNamespace

import pytest

from yunshu_engine.engine import Engine


@pytest.mark.parametrize(
    "pair,label",
    [
        (("[THINK]", "[/THINK]"), False),
        (("<|channel>", "<channel|>"), True),
        (("<ernie:think>", "</ernie:think>"), False),
        (("<think:opensource>", "</think:opensource>"), False),
    ],
)
def test_the_profile_pair_wins_over_unused_think_tokens(pair, label):
    engine = Engine.__new__(Engine)
    vocab = {"<think>": 1, "</think>": 2, pair[0]: 3, pair[1]: 4}
    engine._tokenizer = SimpleNamespace(encode=lambda text, **kw: [vocab[text]])
    engine._reasoning_channel_ids = (3, 4)
    engine._reasoning_channel_names = (*pair, label)
    assert engine._reasoning_markers() == (3, 4, *pair, label)
    # Cached resolution has the same meaning.
    assert engine._reasoning_markers() == (3, 4, *pair, label)
