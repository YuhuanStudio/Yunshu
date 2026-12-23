"""A decode step refused memory should end one row and leave the others their own tokens (B-531).

Expected to fail: the driver has no way to take back one committed step. On the pipelined path (the default) the
previous step's window is committed before its token is read, so undoing the open windows leaves the surviving
rows one position off and they emit wrong tokens (tried 12-23, injected refusal on a tiny model: 8-token rows
diverged at the refusal). Needs "take back one committed step" from the decode set; until then every row ends.
"""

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


@pytest.mark.xfail(
    raises=RuntimeError,
    strict=True,
    reason="B-531: a refused decode step still ends every row",
)
def test_the_survivors_keep_their_tokens():
    lm = TinyLM()
    rows = [("a", prompt(10)), ("b", prompt(12, salt=3)), ("c", prompt(9, salt=5))]
    want = {name: reference(lm, ids, 8) for name, ids in rows}
    d = make(lm)
    for name, ids in rows:
        d.add(request(lm, ids, n=8, handle=name))
    real, calls = d._forward, []

    def forward(batch_rows, lens, tokens):
        hidden = real(batch_rows, lens, tokens)
        calls.append(len(batch_rows))
        if calls.count(len(rows)) == 2:  # the second step of all three rows
            raise RuntimeError("[metal::malloc] Attempting to allocate too much")
        return hidden

    d._forward = forward
    got: dict[str, list[int]] = {}
    while d.busy():
        for event in d.step():
            got.setdefault(event.handle, []).append(event.token)
    assert got["a"] == want["a"] and got["b"] == want["b"]
