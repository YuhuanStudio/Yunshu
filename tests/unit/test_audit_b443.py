"""A draft-LM row catching up with a long context feeds one span per round, not the whole context."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from yunshu_engine.round_driver import draftlm  # noqa: E402


class Cache:
    def is_trimmable(self):
        return True

    def trim(self, n):
        return n


def test_a_long_context_is_fed_one_span_at_a_time(monkeypatch):
    from yunshu_engine.round_driver import generic

    monkeypatch.setattr(generic, "_trimmable", lambda c, n: True)
    fed: list[int] = []
    drafter = object.__new__(draftlm.DraftLMDrafter)
    drafter.cache, drafter.fed = [Cache()], 0
    drafter._forward = lambda tokens: fed.append(len(tokens)) or 7
    context = list(range(draftlm.PREFILL_CHUNK * 2 + 10))
    assert drafter._propose(context, 3) == []
    assert drafter._propose(context, 3) == []
    assert (
        fed == [draftlm.PREFILL_CHUNK] * 2 and drafter.fed == 2 * draftlm.PREFILL_CHUNK
    )
    assert drafter._propose(context, 3) == [7, 7, 7]
