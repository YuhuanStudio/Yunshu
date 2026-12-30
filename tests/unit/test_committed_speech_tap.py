"""Spoken tokens carry their own hidden row through plain, pipelined and drafted decode."""

from __future__ import annotations

import mlx.core as mx
import pytest

from tests.support.round_driver_generic_support import (
    TinyLM,
    cpu_and_clear_log,  # noqa: F401
    make,
    prompt,
    run,
    tokens,
)
from tests.support.round_driver_ngram_support import handle, req, tick_clock  # noqa: F401
from yunshu_engine.round_driver.generic import new_cache
from yunshu_engine.round_driver.speech_tap import CommittedSpeechTap


def test_rejected_drafts_and_queued_positions_are_not_spoken():
    said = []
    tap = CommittedSpeechTap(lambda t, h: said.append((t, h.tolist())))
    assert not tap.needs_full_prefill
    tap.stage(0, [10, 99, 98], mx.array([[1], [2], [3]]))
    tap.accept(1)
    tap.stage(1, [11], mx.array([[4]]))
    tap.stage(2, [12], mx.array([[5]]))  # queued before the current token is emitted
    tap.accept(2)
    tap.accept(3)
    assert said == [(10, [1]), (11, [4]), (12, [5])]


@pytest.mark.parametrize("draft", [False, True])
def test_driver_feeds_only_committed_input_tokens_with_their_hidden(draft):
    lm = TinyLM()
    ids = prompt(12)
    spoken = []
    tap = CommittedSpeechTap(lambda t, h: spoken.append((t, h)))
    h, beside = handle(), handle()
    d = make(lm)
    out = run(
        d,
        [
            req(lm, ids, 49, h, ngram=draft, speech_tap=tap),
            req(lm, prompt(9), 49, beside),
        ],
    )
    written = tokens(out, h)
    assert [t for t, _ in spoken] == written[:-1]
    cache = new_cache(lm)
    lm(mx.array([ids]), cache=cache)
    for token, hidden in spoken:
        expected = lm(
            mx.array([[token]]), cache=cache, return_hidden=True
        ).hidden_states[-1][0, -1]
        assert mx.allclose(hidden, expected, atol=1e-5).item()
    if draft:
        assert h.stats.spec_accepted > 0
    assert (
        len(spoken) == 48
    )  # caller's one extra internal step captures the final visible token
