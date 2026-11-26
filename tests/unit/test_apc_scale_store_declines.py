"""Stride-boundary checkpoint stores the plan refuses must not pay O(prompt) work each."""

from types import SimpleNamespace

import numpy as np
import pytest

from yunshu_engine import apc_manager as am

STRIDE = 2048


def _coordinator(prefill_stride=STRIDE):
    m = am.YunshuAPCManager(
        num_blocks=8,
        block_size=16,
        overrides={"memory_max_gb": 1},
        head_marker=(900, 901),
        prefill_stride=prefill_stride,
    )
    c = object.__new__(am._Coordinator)
    c.manager = m
    c.model = None
    c.plan = SimpleNamespace(
        restorable=True, strategy="checkpoint", legacy_mode="exact"
    )
    return c


def _declined_stores(prompt_tokens: int) -> int:
    """request() probes while every refused stride boundary of one prompt asks to store."""
    c = _coordinator()
    rng = np.random.default_rng(0)
    ids = [int(x) for x in rng.integers(1, 50000, prompt_tokens)]
    c.checkpoint_lengths(ids, set(), begin=True)
    probes = [0]
    real = c.request

    def counting(token_ids):
        probes[0] += 1
        return real(token_ids)

    c.request = counting
    refused = 0
    for end in range(STRIDE, prompt_tokens, STRIDE):
        if end in c._store_lengths:
            continue
        assert c.store_checkpoint(ids[:end], [], extra_hash=0) is False
        refused += 1
    assert refused > 0
    return probes[0]


def test_refused_stride_boundaries_probe_the_request_once_not_per_boundary():
    probes = [_declined_stores(n) for n in (8 * STRIDE, 32 * STRIDE, 128 * STRIDE)]
    assert probes == [
        1,
        1,
        1,
    ]  # was one whole-prompt hash pair per boundary: 7, 31, 127


def test_store_declines_follows_the_plan_the_opt_out_and_release():
    c = _coordinator()
    ids = list(range(1, 4 * STRIDE + 50))
    c.checkpoint_lengths(ids, set(), begin=True)
    kept = next(iter(c._store_lengths))
    assert not c.store_declines(kept)
    assert c.store_declines(STRIDE + 1 if (STRIDE + 1) not in c._store_lengths else 3)
    c.set_store_off(ids)
    assert c.store_declines(kept)
    c.release_store_off(ids)
    assert not c.store_declines(kept)
    # a queued policy replaces the stride rule with its own write points
    policy = {"points": [(STRIDE, 300)], "writes": [(STRIDE, 300)]}
    c.set_request(ids, policy)
    assert not c.store_declines(STRIDE)
    assert c.store_declines(kept) is (kept != STRIDE)
    c.release_request(ids, policy)
    assert not c.store_declines(kept)


@pytest.mark.parametrize("length", [1, 100])
def test_unplanned_prompt_is_never_declined_by_the_cheap_check(length):
    c = _coordinator()
    assert c.store_declines(length) is False
