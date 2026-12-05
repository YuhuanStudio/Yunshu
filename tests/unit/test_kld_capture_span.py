"""Prefill capture marks a window bad when a prompt span does not continue the recorded prompt. A cache that exposes no integer offset (Inkling-2's, a CacheList) used to make EVERY span look
out of order (None != 0): inkling2-final-b / inkling2-fullstack kld_ref and kld_ref_decode ended INFRA "the capture hook wrote no window" (prompt_tokens=9495). The position is then the tokens begun."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from kldcap import capture  # noqa: E402


def test_a_cache_without_an_offset_does_not_mark_the_first_span_bad():
    assert not capture.span_out_of_order(None, begun=0, recorded=0)  # the first chunk
    # the last prompt token after it
    assert not capture.span_out_of_order(None, begun=150, recorded=150)


def test_a_span_that_does_not_continue_the_prompt_is_bad_with_or_without_an_offset():
    # a restored prefix: spans began before this one that were never recorded
    assert capture.span_out_of_order(None, begun=64, recorded=0)
    assert capture.span_out_of_order(128, begun=128, recorded=0)
    assert capture.span_out_of_order(0, begun=0, recorded=64)
    # an offset, when there is one, decides
    assert not capture.span_out_of_order(64, begun=999, recorded=64)


def test_cache_offset_reads_the_first_integer_offset_and_none_when_there_is_none():
    class L:
        def __init__(self, offset):
            self.offset = offset

    assert capture._cache_offset([L(None), L(12)]) == 12
    assert capture._cache_offset([L(object()), L(None)]) is None
    assert capture._cache_offset([]) is None
