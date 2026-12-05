"""``RoundDriver._processed`` no longer rebuilds the row's whole prompt + generated array every token: DRY and a
custom processor take the one new token, an mlx-lm closure the last PENALTY_CONTEXT tokens. The cost (tokens
converted to a device array per step) is the same at n, 4n and 16n tokens of context; the logits are unchanged."""

from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from yunshu_engine.constrained_spec import PENALTY_CONTEXT  # noqa: E402
from yunshu_engine.round_driver import driver as drv  # noqa: E402
from yunshu_engine.sampler_extras import DryProcessor  # noqa: E402
from yunshu_engine.sampling_processors import CustomLogitsProcessor  # noqa: E402

V = 24
STEPS = 6


class _CountingMx:
    """The driver's ``mx`` with ``array(list)`` counting the elements it converts."""

    converted = 0

    def __getattr__(self, name):
        return getattr(mx, name)

    def array(self, x, *a, **k):
        if isinstance(x, list):
            type(self).converted += len(x)
        return mx.array(x, *a, **k)


def _context(n):
    rng = np.random.default_rng(n)
    return [int(t) for t in rng.integers(0, 12, size=n)]


def _run(n, monkeypatch):
    seen_closure, seen_custom = [], []

    def closure(tokens, logits):
        seen_closure.append(tokens.tolist())
        return logits

    closure.__module__ = "mlx_lm.sample_utils"

    def custom(ids, logits):
        seen_custom.append(list(ids))
        return logits

    procs = [CustomLogitsProcessor(custom), DryProcessor(0.8, 1.75, 2), closure]
    ctx = _context(n)
    row = SimpleNamespace(req=SimpleNamespace(processors=procs), context=list(ctx))
    lg = mx.array(np.random.default_rng(1).normal(size=(1, V)).astype(np.float32))
    monkeypatch.setattr(drv, "mx", _CountingMx())
    _CountingMx.converted = 0
    drv.RoundDriver._processed(None, row, lg, first=True)
    first_cost = _CountingMx.converted
    _CountingMx.converted = 0
    outs, snaps = [], []
    for k in range(STEPS):
        # an odd step is preceded by a skipped one: tokens committed without a processor call (thinking-budget forced)
        for j in range(1 + (k % 2)):
            row.context.append(int(np.random.default_rng(100 * k + j).integers(0, 12)))
        snaps.append(list(row.context))
        outs.append(np.array(drv.RoundDriver._processed(None, row, lg, first=False)))
    cost = _CountingMx.converted
    monkeypatch.setattr(drv, "mx", mx)
    ref = DryProcessor(0.8, 1.75, 2)
    for k, (out, ctx_k) in enumerate(zip(outs, snaps, strict=True)):
        want = np.array(ref(mx.array(ctx_k), lg))
        assert np.array_equal(out, want)
        assert seen_custom[1 + k] == ctx_k
        assert seen_closure[1 + k] == ctx_k[-PENALTY_CONTEXT:]
    return first_cost, cost


def test_processed_step_cost_is_flat_in_the_context_length(monkeypatch):
    costs = [_run(n, monkeypatch)[1] for n in (300, 1200, 4800)]
    # only the closure's 20-token window is converted per step
    assert costs[2] <= costs[0] + 8, costs


def test_a_custom_processor_that_keeps_or_mutates_its_list_cannot_corrupt_the_history():
    kept = []

    def custom(ids, logits):
        kept.append(ids)
        ids.append(-1)  # mutate
        ids.reverse()
        return logits

    proc = CustomLogitsProcessor(custom)
    ctx = _context(50)
    row = SimpleNamespace(req=SimpleNamespace(processors=[proc]), context=list(ctx))
    lg = mx.zeros((1, V))
    drv.RoundDriver._processed(None, row, lg, first=True)
    for k in range(4):
        row.context.append(k)
        drv.RoundDriver._processed(None, row, lg, first=False)
        # this call saw the true history (plus its own edit)
        assert sorted(kept[-1]) == sorted([*row.context, -1])
    assert row.context == [*ctx, 0, 1, 2, 3]
    assert len({id(k) for k in kept}) == len(kept)  # a fresh list per call
