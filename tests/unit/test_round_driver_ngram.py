"""Round driver, generic layer: the model-free n-gram / suffix drafter (T3).

The tiny random LM of ``test_round_driver_generic`` (float32, CPU, no near ties) stands in for a
family without a packed layer. Greedy decoding of a random LM falls into short cycles, which is
exactly where prompt lookup wins. The guarantee pinned here is the old verifier's: kept tokens are the
model's top-1 over the window, so on this tie-free model they equal the plain loop; cache offsets
match after every rejected tail (trim); counters report the rounds; rows the drafter cannot serve
(XTC, guided, prompt logprobs, caches that cannot trim) decode plain.
"""

from __future__ import annotations

import pytest

from tests.support.round_driver_generic_support import cpu_and_clear_log, prompt_kwargs  # noqa: F401,F811

pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")
mx = pytest.importorskip("mlx.core")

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
from yunshu_engine.round_driver.ngram import MAX_COOL, NgramDrafter  # noqa: E402


def windows():
    return [c for c in LOG if 1 < c["T"] <= 6 and c["keep"] is None and c["n"] is None]


def test_ngram_tokens_equal_the_plain_loop_and_windows_run():
    lm = TinyLM()
    ids = prompt(12)
    h = handle()
    out = run(make(lm), [req(lm, ids, 48, h)])
    assert tokens(out, h) == reference(lm, ids, 48)
    assert windows(), "no verify window ran: the drafter never engaged"
    st = h.stats
    assert st.spec_mode == "ngram"
    assert st.spec_rounds > 0 and st.spec_drafted >= st.spec_accepted > 0


def test_off_without_the_request_flag():
    lm = TinyLM()
    ids = prompt(12)
    h = handle()
    out = run(make(lm), [req(lm, ids, 40, h, ngram=False)])
    assert tokens(out, h) == reference(lm, ids, 40)
    assert not windows() and h.stats.spec_rounds == 0


def test_trim_leaves_the_cache_where_plain_decode_would():
    lm = TinyLM()
    ids = prompt(10)
    d = make(lm)
    h = handle()
    run(d, [req(lm, ids, 30, h)])
    last = [c for c in LOG if c["T"] == 1 and c["keep"] is None]
    # every window fed only kept positions: the offset of the next call is prompt + fed tokens
    for a, b in zip(LOG, LOG[1:], strict=False):
        if a["keep"] is None and a["n"] is None and a["offset"] >= len(ids):
            assert b["offset"] <= a["offset"] + a["T"]
    assert last or windows()


def test_the_row_drafter_is_the_copy_lookup():
    lm = TinyLM()
    ids = prompt(12)
    d = make(lm)
    h = handle()
    r = req(lm, ids, 40, h)
    d.add(r)
    row = d.rows[0]
    assert row.ngram is not None and type(row.ngram.proposer).__name__ == "CopyProposer"
    drafter = NgramDrafter()
    drafter.steps = 3
    assert drafter.propose([1, 2, 3, 4, 1, 2, 3], 5)[:1] == [4]


def _xtc_params():
    from yunshu_engine.batch_runner import RowParams

    return RowParams(
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        seed=3,
        xtc_probability=0.5,
        xtc_threshold=0.1,
    )


@pytest.mark.parametrize(
    "extra",
    [
        {"sampling": _xtc_params()},
        {"prompt_logprobs": 1},
    ],
)
def test_rows_the_drafter_cannot_serve_decode_plain(extra):
    lm = TinyLM()
    ids = prompt(12)
    d = make(lm)
    d.add(req(lm, ids, 6, **extra))
    assert d.rows[0].ngram is None


@pytest.mark.parametrize("top", [0, 3])
def test_a_logprobs_row_drafts_and_reports_the_bits_of_the_plain_row(top):
    """Asking for logprobs neither stops drafting nor changes a reported value: spec on == spec off, logprobs included
    (the gspec identity cells request logprobs; a row that decoded plain for them left the drafter untested)."""
    lm = TinyLM()
    ids = prompt(12)
    h, off_h = handle(), handle()
    on = run(make(lm), [req(lm, ids, 48, h, logprobs=True, top_logprobs=top)])
    assert windows(), "a logprobs row never drafted"
    assert h.stats.spec_drafted > 0 and h.stats.spec_accepted > 0
    off = run(
        make(lm),
        [req(lm, ids, 48, off_h, ngram=False, logprobs=True, top_logprobs=top)],
    )
    assert tokens(on, h) == tokens(off, off_h) == reference(lm, ids, 48)
    assert [e.logprob for e in on[h]] == [e.logprob for e in off[off_h]]


def test_concurrent_rows_draft_side_by_side_and_equal_solo_and_spec_off():
    lm = TinyLM()
    prompts = [prompt(12, 1), prompt(15, 2), prompt(9, 3)]
    hs = [handle() for _ in prompts]
    out = run(make(lm), [req(lm, p, 48, h) for p, h in zip(prompts, hs, strict=True)])
    for p, h in zip(prompts, hs, strict=True):
        solo_h = handle()
        solo = run(make(lm), [req(lm, p, 48, solo_h)])
        assert tokens(out, h) == tokens(solo, solo_h) == reference(lm, p, 48)
        off_h = handle()
        off = run(make(lm), [req(lm, p, 48, off_h, ngram=False)])
        assert tokens(out, h) == tokens(off, off_h)
        assert h.stats.spec_drafted > 0 and h.stats.spec_accepted > 0, (
            "a concurrent row never drafted"
        )


def test_each_concurrent_row_is_timed_on_its_own_forward(monkeypatch):
    lm = TinyLM()
    d = make(lm)
    seen = []
    orig = NgramDrafter.observe_step

    def spy(self, length, seconds):
        seen.append((id(self), length, seconds))
        return orig(self, length, seconds)

    monkeypatch.setattr(NgramDrafter, "observe_step", spy)
    ps = [prompt(12, 1), prompt(15, 2)]
    run(d, [req(lm, p, 30) for p in ps])
    assert len({i for i, _, _ in seen}) == 2
    assert all(s > 0 for _, _, s in seen)
    assert any(n > 1 for _, n, _ in seen), "no window was timed"


def test_a_seeded_sampled_row_drafts_and_keeps_its_plain_stream():
    """A keyed draw depends on the logits, the seed and the position only: drafting cannot move the stream. The
    temperature is low so the random model still falls into the cycles prompt lookup finds (at 1.0 it never repeats)."""
    from yunshu_engine.batch_runner import RowParams

    cold = RowParams(temperature=0.05, top_p=1.0, top_k=0, min_p=0.0, seed=5)
    lm = TinyLM()
    ids = prompt(12)
    plain_h, h = handle(), handle()
    plain = run(make(lm), [req(lm, ids, 40, plain_h, ngram=False, sampling=cold)])
    out = run(make(lm), [req(lm, ids, 40, h, sampling=cold)])
    assert tokens(out, h) == tokens(plain, plain_h)
    assert windows(), "a sampled row never drafted"


def test_a_greedy_drafting_row_equals_solo_beside_a_seeded_sampled_row():
    lm = TinyLM()
    ids, other = prompt(12, 1), prompt(14, 2)
    h, hs = handle(), handle()
    # the sampled row outlives the greedy one: every window the greedy row drafts ran beside it
    out = run(
        make(lm),
        [
            req(lm, ids, 40, h),
            req(lm, other, 120, hs, ngram=False, sampling=_params(seed=5)),
        ],
    )
    solo_h = handle()
    solo = run(make(lm), [req(lm, ids, 40, solo_h)])
    assert tokens(out, h) == tokens(solo, solo_h) == reference(lm, ids, 40)
    samp_h = handle()
    samp = run(
        make(lm), [req(lm, other, 120, samp_h, ngram=False, sampling=_params(seed=5))]
    )
    assert tokens(out, hs) == tokens(samp, samp_h)
    assert h.stats.spec_accepted > 0, (
        "the greedy row never drafted beside the sampled row"
    )


def test_a_cache_that_cannot_trim_decodes_plain(monkeypatch):
    lm = TinyLM()
    ids = prompt(12)
    d = make(lm)
    monkeypatch.setattr(d.batch, "can_trim", lambda extra=0, row=None: False)
    h = handle()
    out = run(d, [req(lm, ids, 30, h)])
    assert tokens(out, h) == reference(lm, ids, 30)
    assert not windows()


def test_length_limit_cuts_the_window():
    lm = TinyLM()
    ids = prompt(12)
    h = handle()
    out = run(make(lm), [req(lm, ids, 7, h)])
    assert tokens(out, h) == reference(lm, ids, 7)
    assert out[h][-1].finish == "length"


def test_ngram_replies_have_their_own_apc_namespace():
    d = make(TinyLM())
    assert d.apc_salt(5, False, ngram=True) != d.apc_salt(5, False)


def test_backoff_after_misses_and_reset_on_a_hit():
    n = NgramDrafter("ngram")
    n.steps = 3
    ctx = [1, 2, 3, 1, 2, 3, 1, 2]
    assert n.propose(ctx, 5) == [3, 1, 2]
    n.observe(3, 0)
    assert n.propose(ctx, 5) == []  # cooling: one step out
    assert n.cool == 0
    for _ in range(10):
        n.cool = 0
        n.observe(3, 0)
    assert n.cool == MAX_COOL
    n.observe(3, 1)
    assert n.misses == 0
    assert n.propose(ctx, 0) == []


def test_a_rotating_cache_that_would_wrap_cannot_trim():
    from mlx_vlm.models import cache as vc

    from yunshu_engine.round_driver.generic import _trimmable

    c = vc.RotatingKVCache(max_size=8, keep=0)
    k = mx.zeros((1, 1, 6, 4))
    c.update_and_fetch(k, k)
    assert _trimmable(c, 1) and not _trimmable(
        c, 2
    )  # 6 + 2 = 8: a full ring refuses trim
    assert _trimmable(vc.KVCache(), 99)


def test_long_prompts_still_draft():
    # no context-length cap silences drafts on a longer prompt
    from yunshu_engine.round_driver.ngram import make_proposer

    ctx = list(range(100, 40000)) + [7, 8, 9, 10, 5, 7, 8, 9]
    assert make_proposer().propose(ctx)[:1] == [10]


CTX = [1, 2, 3, 1, 2, 3, 1, 2]


def warmed(plain_ms=20.0, window_ms=None, rates=None):
    n = NgramDrafter("ngram")
    for _ in range(3):  # warm-up: plain steps measure the plain cost, no proposals
        assert n.propose(CTX, 5) == []
        n.observe_step(1, plain_ms / 1e3)
    n.observe_step(1, plain_ms / 1e3)
    for length, ms in (window_ms or {}).items():
        n.cost.observe(length, ms)
    if rates is not None:
        n.rates[: len(rates)] = rates
    return n


def test_the_first_window_runs_at_full_depth_and_measures_its_cost():
    n = warmed()
    assert n.propose(CTX, 5) == [3, 1, 2]  # nothing measured above T=1 yet: explore
    n.observe_step(4, 0.030)
    assert n.cost.explored and 4 in n.cost.points


def test_a_row_whose_windows_cost_more_than_they_land_decodes_plain_then_reprobes():
    n = warmed(
        20.0, {4: 80.0}, [0.3] * 5
    )  # 4 positions cost 4x a plain step, drafts land 30%
    assert n.propose(CTX, 5) == [] and n.cool > 0 and n.probe
    n.cool = 0
    assert n.propose(CTX, 5) == [3]  # one depth-1 window re-measures
    assert not n.probe


def test_a_cheaper_window_measurement_turns_drafting_back_on():
    n = warmed(20.0, {4: 80.0}, [0.8] * 5)
    assert n.propose(CTX, 5) == []
    n.cool = 0
    n.propose(CTX, 5)
    for _ in range(6):
        n.observe_step(2, 0.022)
        n.observe_step(4, 0.026)
    assert n.propose(CTX, 5) == [3, 1, 2]
