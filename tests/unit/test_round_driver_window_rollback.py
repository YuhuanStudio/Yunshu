"""Round driver, generic layer: a decode window rolls back through cache transactions, not only ``trim``.

DeepSeek-V4 and GLM-5.3 carry caches that ``trim`` cannot cut: a sliding window that has wrapped, pooled
(compressed) KV, recurrent state. mlx-vlm's ``start_speculative_cache`` makes each of them rollback-able
(``SpeculativeCacheTransaction``); the generic layer opens one per row whose window may be rejected and commits
the kept prefix. The tiny LM below keeps a REAL ``RotatingKVCache`` that wraps mid-reply: before the
transaction a row whose window would wrap decoded plain (``_trimmable`` false); now windows keep running and
the tokens equal the plain loop.
"""

from __future__ import annotations

import pytest

from tests.support.round_driver_generic_support import (  # noqa: F401,F811
    DIM,
    HEADS,
    TinyLM,
    _first,
    _Out,
    cpu_and_clear_log,
)
from tests.support.round_driver_window_rollback_support import WINDOW, SlidingLM, mx  # noqa: F401,F811

pytest.importorskip("mlx_vlm")

from tests.support.round_driver_generic_support import (  # noqa: E402
    LOG,
    make,
    prompt,
    reference,
    run,
    tokens,
)
from tests.support.round_driver_ngram_support import handle, req, tick_clock  # noqa: E402, F401, F811
from yunshu_engine.round_driver import generic  # noqa: E402


def _windows_after_wrap():
    return [
        c
        for c in LOG
        if 1 < c["T"] <= 6
        and c["keep"] is None
        and c["n"] is None
        and c["offset"] >= WINDOW
    ]


def test_windows_keep_running_after_the_sliding_window_wrapped():
    lm = SlidingLM()
    ids = prompt(12)
    h = handle()
    out = run(make(lm), [req(lm, ids, 90, h)])
    assert tokens(out, h) == reference(lm, ids, 90)
    assert h.stats.spec_accepted > 0
    assert _windows_after_wrap(), (
        "no verify window ran once the sliding window had wrapped"
    )


def test_the_sliding_model_does_not_depend_on_the_process_rng(monkeypatch):
    """Another test's leftover thread advances the global RNG state between the seed and the draws: the model (embedding and blocks) must
    come out the same."""
    a = SlidingLM()
    seed = mx.random.seed

    def raced(s):
        seed(s)
        mx.random.normal((5,))  # what a racing thread does right after the seed

    monkeypatch.setattr(mx.random, "seed", raced)
    b = SlidingLM()
    assert mx.array_equal(a.embed.weight, b.embed.weight).item()
    assert mx.array_equal(a.blocks[0].qkv.weight, b.blocks[0].qkv.weight).item()
    assert mx.array_equal(a.blocks[1].ff.weight, b.blocks[1].ff.weight).item()


def test_rejected_windows_leave_the_rotating_cache_as_plain_decode_does():
    lm = SlidingLM()
    ids = prompt(12)
    d = make(lm)
    h = handle()
    out = run(d, [req(lm, ids, 70, h)])
    # the reply after many rejected tails equals the plain loop token for token (cache content included)
    assert tokens(out, h) == reference(lm, ids, 70)
    assert h.stats.spec_drafted > h.stats.spec_accepted, "no draft was ever rejected"


def test_can_trim_means_every_cache_can_roll_back():
    from mlx_vlm.models import cache as vc

    class Pool(vc.PoolingCache):
        pass

    wrapped = vc.RotatingKVCache(max_size=8, keep=0)
    wrapped.update_and_fetch(mx.zeros((1, 1, 20, 4)), mx.zeros((1, 1, 20, 4)))
    assert not generic._trimmable(wrapped, 2)  # trim alone cannot cut a wrapped window
    assert generic.rolls_back(wrapped, 2)  # the transaction can
    assert generic.rolls_back(vc.CacheList(vc.KVCache(), vc.PoolingCache(4)), 5)
    assert generic.rolls_back(vc.ArraysCache(size=2), 5)


def test_sliding_lm_weights_do_not_depend_on_the_process_wide_rng():
    from mlx.utils import tree_flatten

    a = SlidingLM()
    mx.random.uniform(
        shape=(7,)
    )  # whatever else draws from the global state between two constructions
    b = SlidingLM()
    for (na, pa), (nb, pb) in zip(
        tree_flatten(a.blocks[0].parameters()),
        tree_flatten(b.blocks[0].parameters()),
        strict=True,
    ):
        assert na == nb and bool(mx.all(pa == pb)), na


def test_a_neighbour_row_is_untouched_by_another_rows_rejected_windows():
    """MS-023: two rows share the decode rounds; each row's rejected tails (wrapped sliding window, transactions) are
    rolled back on its own caches, so each reply equals the plain one-row loop whatever its neighbour rejected."""
    lm = SlidingLM()
    ids_a, ids_b = prompt(12), prompt(30)
    ha, hb = handle(), handle()
    out = run(make(lm), [req(lm, ids_a, 70, ha), req(lm, ids_b, 70, hb)])
    assert tokens(out, ha) == reference(lm, ids_a, 70)
    assert tokens(out, hb) == reference(lm, ids_b, 70)
    assert (
        ha.stats.spec_drafted > ha.stats.spec_accepted
        or hb.stats.spec_drafted > hb.stats.spec_accepted
    )


def test_which_windows_draft_does_not_depend_on_the_machines_speed(monkeypatch):
    """The drafter's window depth follows the measured cost of a step per window length, so a machine whose windows run
    slower than plain steps (a loaded CPU) silences drafting and the drafted / rejected counts above would flake. The
    fixture clock makes the cost flat; a hostile cost (every window 50x a plain step) shows the dependence is real."""
    from yunshu_engine.round_driver.ngram import NgramDrafter

    lm = SlidingLM()
    ids = prompt(12)
    flat = handle()
    run(make(lm), [req(lm, ids, 70, flat)])
    assert flat.stats.spec_drafted > flat.stats.spec_accepted > 0

    orig = NgramDrafter.observe_step

    def hostile(self, length, seconds):
        return orig(self, length, seconds * (50 if length > 1 else 1))

    monkeypatch.setattr(NgramDrafter, "observe_step", hostile)
    slow = handle()
    out = run(make(lm), [req(lm, ids, 70, slow)])
    assert tokens(out, slow) == reference(lm, ids, 70)  # speed never changes the reply
    assert slow.stats.spec_drafted < flat.stats.spec_drafted
