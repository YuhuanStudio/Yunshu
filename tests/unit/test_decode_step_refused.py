"""A decode step refused memory leaves every row its own tokens (B-531): the rows go back to their last sent token."""

from __future__ import annotations

import pytest

from tests.support.round_driver_generic_support import (  # noqa: F401,F811
    TinyLM,
    cpu_and_clear_log,  # noqa: F401,F811
    make,
    prompt,
    reference,
    request,
)

pytest.importorskip("mlx_vlm")


def test_every_row_keeps_its_tokens():
    lm = TinyLM()
    rows = [("a", prompt(10)), ("b", prompt(12, salt=3)), ("c", prompt(9, salt=5))]
    want = {name: reference(lm, ids, 8) for name, ids in rows}
    d = make(lm)
    for name, ids in rows:
        d.add(request(lm, ids, n=8, handle=name))
    real, calls, refused = d._forward, [], []

    def forward(batch_rows, lens, tokens):
        hidden = real(batch_rows, lens, tokens)
        calls.append(len(batch_rows))
        if not refused and calls.count(len(rows)) == 2:  # the second step of all three
            refused.append(1)
            raise RuntimeError("[metal::malloc] Attempting to allocate too much")
        return hidden

    d._forward = forward
    got: dict[str, list[int]] = {}
    while d.busy():
        for event in d.step():
            got.setdefault(event.handle, []).append(event.token)
    assert refused and not d.failed and got == want
