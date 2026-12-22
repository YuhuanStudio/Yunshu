"""A processor that reads no history is not handed an array of the whole context for every token."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from yunshu_engine.round_driver.driver import RoundDriver  # noqa: E402
from yunshu_engine.text_logit_processors import LogitBias, TokenBan  # noqa: E402


def test_context_free_processors_get_no_context():
    seen = []

    class Spy(TokenBan):
        def __call__(self, tokens, logits):
            seen.append(int(tokens.size))
            return logits

    row = SimpleNamespace(
        context=list(range(5000)), req=SimpleNamespace(processors=[Spy([1])])
    )
    RoundDriver._processed(SimpleNamespace(), row, mx.zeros((1, 8)), True)
    assert seen == [0]
    assert TokenBan([1]).context_free and not TokenBan([1], floor=4).context_free
    assert LogitBias.context_free
