"""Prompt-copy windows on the generic layer's model-free rows (the same shared block as the head-drafted layers).

The copier is made to propose what plain decode produces next; the row verifies one wide window per round on the
one-token arithmetic, so the stream equals the plain loop whatever is proposed."""

from __future__ import annotations

import pytest

from tests.support.round_driver_generic_support import cpu_and_clear_log  # noqa: F401,F811

pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from tests.support.round_driver_generic_support import (  # noqa: E402
    LOG,
    TinyLM,
    _params,
    make,
    prompt,
    reference,
    run,
    tokens,
)
from tests.support.round_driver_ngram_support import handle, req, tick_clock  # noqa: E402, F401, F811


def wide_windows():
    return [c for c in LOG if c["T"] > 6 and c["keep"] is None and c["n"] is None]


@pytest.mark.parametrize("sampled", [False, True])
@pytest.mark.parametrize("corrupt_at", [None, 1])
def test_copy_windows_equal_the_plain_loop_and_are_wider_than_ngram_windows(
    monkeypatch, corrupt_at, sampled
):
    from yunshu_engine import copy_drafter

    lm = TinyLM()
    ids = prompt(12)
    sampling = {"sampling": _params(seed=5)} if sampled else {}
    if sampled:  # the stream the same seed gives without any drafting
        plain_h = handle()
        truth = tokens(
            run(make(lm), [req(lm, ids, 48, plain_h, ngram=False, **sampling)]), plain_h
        )
    else:
        truth = reference(lm, ids, 48)
    proposed, judged = [], []

    def oracle(self, max_draft=None):
        n = len(self.ctx) - len(ids)
        fut = list(truth[n : n + (max_draft or self.max_draft)])
        if len(fut) < 2:
            return []
        if corrupt_at is not None and len(fut) > corrupt_at:
            fut[corrupt_at] = (fut[corrupt_at] + 1) % 50
        proposed.append(fut)
        return fut

    monkeypatch.setattr(copy_drafter.CopyDrafter, "draft", oracle)
    real = copy_drafter.CopyDrafter.observe_copy

    def observe(self, n, accepted, *a, **k):
        judged.append((n, accepted))
        return real(self, n, accepted, *a, **k)

    monkeypatch.setattr(copy_drafter.CopyDrafter, "observe_copy", observe)
    h = handle()
    h.stats.spec_copy_rounds = h.stats.spec_copy_tokens = 0
    out = run(make(lm), [req(lm, ids, 48, h, **sampling)])
    assert tokens(out, h) == truth
    assert proposed and judged, "no copy window was taken"
    assert wide_windows(), "no window wider than the n-gram depth ran"
    if corrupt_at is None:
        assert any(n == a for n, a in judged), "a faithful copy never landed whole"
    else:
        assert all(a <= corrupt_at for n, a in judged if n > corrupt_at)
    assert (
        h.stats.spec_copy_rounds > 0
        and h.stats.spec_copy_tokens >= h.stats.spec_copy_rounds
    )
