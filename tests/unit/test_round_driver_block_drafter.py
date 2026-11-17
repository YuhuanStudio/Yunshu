"""Round driver, generic layer: block drafters (DSpark, DFlash2) read the target's tap hiddens per row.

A block drafter declares ``taps`` (target layers whose hiddens it reads). The layer then captures them on
every upstream call of its row: the prompt's last ``window`` positions (``absorb`` at the end of prefill) and
the kept positions of every decode step. The drafter is per row (``lone_only`` False), so concurrent rows
draft side by side and each row's tokens equal the plain loop. The drafter below is an oracle with
deliberate misses; what is pinned is the plumbing: which hidden rows reach ``absorb``, that rejected
positions never do, and solo == concurrent.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from test_round_driver_generic import (  # noqa: E402
    TinyLM,
    _Out,
    cpu_and_clear_log,  # noqa: F401  (autouse fixture)
    make,
    prompt,
    prompt_kwargs,
    reference,
    run,
    tokens,
)

from yunshu_engine.round_driver import driver as drv  # noqa: E402
from yunshu_engine.round_driver.ngram import NgramDrafter  # noqa: E402

TAPS = (0, 1)


class TapLM(TinyLM):
    """TinyLM with the upstream ``capture_layer_ids`` call: block outputs of those layers, before the norm."""

    def __call__(self, inputs, inputs_embeds=None, cache=None, **kwargs):
        ids = kwargs.pop("capture_layer_ids", None)
        x = self.embed(inputs) if inputs_embeds is None else inputs_embeds
        seen = {}
        for i, (block, c) in enumerate(zip(self.blocks, cache, strict=True)):
            x = block(x, c)
            seen[i] = x
        x = mx.fast.rms_norm(x, None, 1e-6)
        if kwargs.get("logits_to_keep") is not None:
            x = x[:, -kwargs["logits_to_keep"] :]
        out = _Out(self.embed.as_linear(x))
        if ids:
            out.hidden_states = [seen[i] for i in ids]
        return out


class Oracle(NgramDrafter):
    """Proposes the true greedy continuation, with a wrong second draft on every third proposal."""

    name = mode = "block-oracle"
    lone_only = False
    taps = TAPS
    window = 6

    def __init__(self, ref, prompt_len):
        super().__init__("oracle", proposer=object())
        self.ref, self.prompt_len = ref, prompt_len
        self.k = 3
        self.absorbed: list[int] = []  # rows per absorb call
        self.rows = []
        self.calls = 0

    def absorb(self, hidden):
        self.absorbed.append(int(hidden.shape[0]))
        self.rows.append(hidden)

    def _propose(self, context, room):
        g = len(context) - self.prompt_len
        out = list(self.ref[g : g + room])
        self.calls += 1
        if self.calls % 3 == 0 and len(out) > 1:
            out[1] = (out[1] + 1) % 64
        return out


class Handle:
    def __init__(self):
        self.stats = SimpleNamespace(
            spec_drafted=0, spec_accepted=0, spec_rounds=0, spec_mode=None
        )


def _req(lm, ids, n, h):
    return drv.Request(
        ids,
        n,
        handle=h,
        prompt_kwargs=prompt_kwargs(lm, ids),
        draft=False,
        ngram=True,
    )


def _driver(lm, drafters):
    d = make(lm)
    it = iter(drafters)
    d.row_drafters = SimpleNamespace(make=lambda: next(it))
    return d


def test_prompt_tail_and_kept_positions_reach_the_drafter():
    lm = TapLM()
    ids = prompt(14)
    n = 30
    ref = reference(lm, ids, n + 8)
    o = Oracle(ref, len(ids))
    h = Handle()
    out = run(_driver(lm, [o]), [_req(lm, ids, n, h)])
    assert tokens(out, h) == ref[:n]
    # first absorb: the prompt's last ``window`` positions; then only kept positions, every one exactly once
    assert o.absorbed[0] == o.window
    assert all(rows.shape[1] == len(TAPS) * 32 for rows in o.rows)
    assert h.stats.spec_accepted > 0 and h.stats.spec_drafted > h.stats.spec_accepted
    # rows absorbed == positions the target cache holds (rejected draft positions never reach the ring)
    assert sum(o.absorbed[1:]) == n - 1


def test_concurrent_rows_draft_side_by_side_and_equal_solo():
    lm = TapLM()
    prompts = [prompt(12, 1), prompt(15, 2)]
    n = 24
    refs = [reference(lm, p, n + 8) for p in prompts]
    oracles = [Oracle(r, len(p)) for r, p in zip(refs, prompts, strict=True)]
    hs = [Handle(), Handle()]
    d = _driver(lm, oracles)
    out = run(d, [_req(lm, p, n, h) for p, h in zip(prompts, hs, strict=True)])
    for r, h in zip(refs, hs, strict=True):
        assert tokens(out, h) == r[:n]
    # both rows drafted while the other row was decoding (before this change: one row at a time)
    assert all(h.stats.spec_rounds > 0 for h in hs)
    assert all(o.calls > 0 for o in oracles)


def test_a_row_without_taps_captures_nothing():
    lm = TapLM()
    ids = prompt(10)
    d = make(lm)
    h = Handle()
    out = run(d, [_req(lm, ids, 8, h)])
    assert tokens(out, h) == reference(lm, ids, 8)
    assert d.batch.taps == [None]


_ = _Out  # re-exported fixtures keep the import used


def test_driver_drafted_counter_follows_a_block_drafter_row():
    lm = TapLM()
    ids = prompt(14)
    n = 30
    ref = reference(lm, ids, n + 8)
    h = Handle()
    d = _driver(lm, [Oracle(ref, len(ids))])
    run(d, [_req(lm, ids, n, h)])
    assert h.stats.spec_drafted > 0
    assert (
        d.drafted == h.stats.spec_drafted
    )  # read 0 before: only the head's chain counted it
    assert d.accepted == h.stats.spec_accepted


@pytest.mark.parametrize("seed", range(12))
def test_a_jittery_clock_does_not_change_what_reaches_the_drafter(monkeypatch, seed):
    """Regression: the window depth came from measured step times, so a loaded machine flipped
    ``test_prompt_tail_and_kept_positions_reach_the_drafter``. Random step times must change nothing."""
    import random

    rng = random.Random(seed)
    clock = [0.0]

    def jitter():
        clock[0] += rng.random() * 0.05
        return clock[0]

    monkeypatch.setattr(drv.time, "perf_counter", jitter)
    test_prompt_tail_and_kept_positions_reach_the_drafter()
