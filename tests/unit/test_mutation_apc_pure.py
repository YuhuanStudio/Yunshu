"""Mutation-survivor kills for the APC prefix arithmetic (MUTATION_1126)."""

from __future__ import annotations

import numpy as np

from yunshu_engine.apc_manager import ANCHOR_MIN_GAP, _match_len, anchor_gap, thin_chain


def _a(*xs):
    return np.array(xs, dtype=np.int32)


def test_match_len_whole_checkpoint_when_it_fits_exactly():
    assert _match_len(_a(1, 2, 3, 4), _a(1, 2, 3, 4), 4, 4, False) == 4
    assert _match_len(_a(1, 2, 3, 4), _a(1, 2, 3, 4), 3, 4, False) == 0


def test_match_len_trimmable_floors_to_complete_blocks_before_the_first_difference():
    prompt = _a(1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
    stored = _a(1, 2, 3, 4, 5, 9, 9, 9)
    assert _match_len(prompt, stored, 10, 4, True) == 4
    assert _match_len(prompt, stored, 10, 1, True) == 5  # first difference at index 5
    assert _match_len(prompt, stored, 10, 4, False) == 0


def test_anchor_gap_is_a_third_of_the_length_above_the_floor():
    assert anchor_gap(30 * ANCHOR_MIN_GAP) == 10 * ANCHOR_MIN_GAP
    assert anchor_gap(10) == ANCHOR_MIN_GAP


def test_thin_chain_keeps_an_anchor_exactly_one_gap_below_the_next():
    g = ANCHOR_MIN_GAP
    chain = {"a": g // 2, "b": g}
    # b - 0 == gap: not closer than the gap
    assert thin_chain(chain, 100 * g) == ["a", "b"]
    # closer: a is redundant
    assert thin_chain({"a": g // 2, "b": g - 1}, 100 * g) == ["b"]


def test_restore_is_refused_when_the_suffix_after_it_is_not_text_only():
    import pytest

    mx = pytest.importorskip("mlx.core")
    from tests.support.apc_manager_support import _cache, _coordinator, _mgr

    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        manager = _mgr(prefill_stride=64)
        ids = list(range(512))
        manager.store_exact_cache(ids[:320], _cache(320), extra_hash=7)

        def look(text_only):
            return _coordinator(manager).lookup(
                ids + [999],
                extra_hash=7,
                safe_lookup_min=0,
                suffix_is_text_only=lambda _n: text_only,
                prefix_has_media=lambda _n: False,
            )

        assert look(True)["prefix_len"] == 320
        assert look(False) is None  # a media suffix would start mid-image: never a hit
    finally:
        mx.set_default_device(device)


def test_checkpoint_policy_lookup_refuses_a_restore_whose_suffix_is_not_text_only():
    # MUTATION2 APC-11: the checkpoint-policy branch (a declared plan) must apply the same media
    # suffix rule as the canonical branch; with the clause dropped a media suffix was restored.
    import pytest

    mx = pytest.importorskip("mlx.core")
    from mlx_vlm.models.cache import ArraysCache

    from tests.support.apc_manager_support import _coordinator, _mgr

    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        manager = _mgr(prefill_alignment=64)
        c = _coordinator(manager)
        first = list(range(300))
        plan = {
            "points": [(128, 300), (256, 300)],
            "writes": [(128, 300), (256, 300)],
            "lookup_points": [128, 256],
            "tail": 256,
            "written": 0,
        }
        c.set_request(first, plan)
        c.checkpoint_lengths(first, set())
        rec = ArraysCache(1)
        rec.cache = [mx.ones((1, 2, 3))]
        for n in (128, 256):
            assert c.store_checkpoint(first[:n], [rec])
        second = first + list(range(1000, 1200))

        def look(text_only):
            policy = dict(plan, lookup_points=[128, 256])
            c.set_request(second, policy)
            try:
                return c.lookup(
                    second,
                    extra_hash=0,
                    safe_lookup_min=0,
                    suffix_is_text_only=text_only,
                    prefix_has_media=lambda _n: False,
                )
            finally:
                c.release_request(second, policy)

        assert look(lambda n: True)["prefix_len"] == 256
        # only the shorter point leaves a text-only suffix: it, not the longer one, is restored
        assert look(lambda n: n <= 128)["prefix_len"] == 128
        assert look(lambda n: False) is None
    finally:
        mx.set_default_device(device)
