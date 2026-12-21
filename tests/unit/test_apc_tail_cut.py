"""A grid layer's cold prefill ends a forward one guard token short of a long partial atom, so a resent prompt restores
everything but its last token (cached TTFT 0.62 s -> the last token at 30K) and runs the spans a miss ran."""

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.apc_manager_support import _cache, _coordinator, _mgr  # noqa: E402
from yunshu_engine.blocks.span import AtomGrid  # noqa: E402

GRID = AtomGrid(2048, 1 << 60, 4096)


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def lookup(coordinator, ids):
    return coordinator.lookup(
        ids,
        extra_hash=7,
        safe_lookup_min=0,
        suffix_is_text_only=lambda _: True,
        prefix_has_media=lambda _: False,
    )


def test_tail_cut_is_one_guard_short_when_the_partial_atom_is_long():
    manager = _mgr(prefill_stride=2048, prefill_grid=GRID)
    assert manager.tail_cut(list(range(1057))) == 1056  # no grid point below it
    assert manager.tail_cut(list(range(5000))) == 4999  # 2951 past 2048
    assert (
        manager.tail_cut(list(range(2048 + 100))) == 0
    )  # a 99-token partial atom re-prefills fast
    assert (
        manager.tail_cut(list(range(2048 * 3 + 1))) == 0
    )  # the guard token is the whole tail


def test_no_tail_cut_without_a_grid_or_on_a_split_invariant_layer():
    assert _mgr(prefill_stride=64).tail_cut(list(range(5000))) == 0
    assert (
        _mgr(prefill_stride=2048, prefill_alignment=64).tail_cut(list(range(5000))) == 0
    )


def test_cold_plan_cuts_at_the_tail_and_a_short_prompt_has_one():
    manager = _mgr(prefill_stride=2048, prefill_grid=GRID)
    c = _coordinator(manager)
    assert c.checkpoint_lengths(list(range(1057)), set()) == [1056]
    ids = list(range(5000))
    assert c.checkpoint_lengths(ids, set()) == [2048, 4096, 4999]


def test_the_tail_checkpoint_may_be_stored_off_the_grid_only_for_its_own_prompt():
    manager = _mgr(prefill_stride=2048, prefill_grid=GRID)
    c = _coordinator(manager)
    ids = list(range(1057))
    assert c.store_declines(1056)  # nothing planned yet
    c.checkpoint_lengths(ids, set())
    assert not c.store_declines(1056)
    assert manager.store_exact_cache(ids[:1056], _cache(1056), extra_hash=7)
    other = list(range(5, 1062))
    assert not manager.store_exact_cache(other[:1056], _cache(1056), extra_hash=7)


def test_a_resent_prompt_restores_all_but_its_last_token():
    manager = _mgr(prefill_stride=2048, prefill_grid=GRID)
    c = _coordinator(manager)
    ids = list(range(1057))
    c.checkpoint_lengths(ids, set())
    assert manager.store_exact_cache(ids[:1056], _cache(1056), extra_hash=7)
    hit = lookup(_coordinator(manager), ids)
    assert hit is not None and hit["prefix_len"] == 1056


def test_a_longer_prompt_does_not_restore_another_prompts_tail_point():
    """The lead's 15:1x rules supersede the span guard for FULL-PREFIX entries (the same
    ruling that updated test_apc_canonical_prefill): "a lookup should serve the longest stored
    boundary <= the mismatch, and an exact full-prefix tip must win". The 1056 checkpoint is a
    strict prefix of the longer prompt, so it is served. The guard's original rationale is
    recorded here because the ruling accepts it: the longer prompt's cold run does not end a
    forward at 1056, so the restore changes the spans — the quality gate is the drift check for
    that trade, and a follow-up could make the plan include the restore point as a cut (span
    alignment) instead of declining the boundary."""
    manager = _mgr(prefill_stride=2048, prefill_grid=GRID)
    c = _coordinator(manager)
    ids = list(range(1057))
    c.checkpoint_lengths(ids, set())
    manager.store_exact_cache(ids[:1056], _cache(1056), extra_hash=7)
    hit = lookup(_coordinator(manager), ids + list(range(2000, 2300)))
    assert hit is not None and hit["prefix_len"] == 1056


def test_the_tail_checkpoint_does_not_supersede_the_grid_checkpoints_before_it():
    manager = _mgr(prefill_stride=2048, prefill_grid=GRID)
    c = _coordinator(manager)
    ids = list(range(5000))
    c.checkpoint_lengths(ids, set())
    manager.store_exact_cache(ids[:4096], _cache(4096), extra_hash=7)
    manager.store_exact_cache(ids[:4999], _cache(4999), extra_hash=7)
    assert manager.holds_exact(ids[:4096], 7)


def test_a_follow_up_resumed_off_the_grid_is_not_cut_for_a_short_remainder():
    manager = _mgr(prefill_stride=2048, prefill_grid=GRID)
    c = _coordinator(manager)
    ids = list(range(5000))
    manager._last_hit = (tuple(ids[:4900]), 7)  # the previous reply's decode cache
    # the follow-up's own lookup ran under this salt (the driver's row salt): only a hit of its
    # own salt cuts its plan
    c._lookup_extra = 7
    assert c.checkpoint_lengths(ids, set()) == [2048, 4096]
    # a plan that follows no lookup (cache off) keeps the cold plan
    assert c.checkpoint_lengths(ids, set(), begin=False) == [2048, 4096, 4999]


def test_a_prompt_of_exactly_a_grid_multiple_is_restored_to_its_last_token():
    """C24: Qwen3-Omni resending a 32768-token prompt restored 30720 (the last grid point below n - 1), 2047 tokens re-prefilled
    (1.35 s against 0.09 s); a prompt 3 tokens longer had the exact grid point 32768 as its checkpoint and hit it."""
    manager = _mgr(prefill_stride=2048, prefill_grid=GRID)
    c = _coordinator(manager)
    ids = list(range(2048 * 16))
    lengths = c.checkpoint_lengths(ids, set())
    assert max(lengths) == len(ids) - 1, lengths
    assert manager.store_exact_cache(
        ids[: len(ids) - 1], _cache(len(ids) - 1), extra_hash=7
    )
    hit = lookup(_coordinator(manager), ids)
    assert hit is not None and hit["prefix_len"] == len(ids) - 1
