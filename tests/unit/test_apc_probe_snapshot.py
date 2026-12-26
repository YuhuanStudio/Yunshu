"""SPEC-130: the probe snapshot answers exactly what the scan answers, in every tier.

`YunshuAPCManager.probe_exact_snapshot` takes one pass over the RAM tier so `_lookup_planned`'s
descending re-probe walks a list instead of comparing a long prompt with every entry again. That is a
cache-restore path: a snapshot that answered differently would restore a different prefix. These cases
run the old call and the new one over the same manager and demand the same number, the same tier, and
the same statistics afterwards.
"""

from __future__ import annotations

import random
import types

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_vlm.models.cache import (  # noqa: E402
    ArraysCache,
    KVCache,
    RotatingKVCache,
)

from yunshu_engine.apc_manager import YunshuAPCManager, _sequence_hash  # noqa: E402

CASES = 2_000
CAP = 512


class FakeWarm:
    """The WARM tier's question, answered from a fixed table (probe_exact_length asks it once)."""

    def __init__(self, table):
        self.table = table
        self.asked = []

    def find(self, tokens, extra_hash, maximum, minimum):
        self.asked.append((maximum, minimum))
        best = None
        for n, value in self.table:
            if minimum < n <= maximum and (best is None or value > best[1]):
                best = (n, value)
        return best


class FakeDisk:
    """The SSD index's question, answered from a fixed table (and counted, so a test can see it asked once)."""

    def __init__(self, table):
        self.table = table
        self.asked = []

    def find_exact_prefix(
        self, tokens, extra_hash, max_prefix_tokens, min_prefix_tokens, block_size
    ):
        self.asked.append((max_prefix_tokens, min_prefix_tokens, block_size))
        best = None
        for n, value in self.table:
            if min_prefix_tokens < n <= max_prefix_tokens and (
                best is None or value > best[1]
            ):
                best = (n, value)
        return best


def _kv_cache(length: int) -> KVCache:
    """A dense KV cache of CAP tokens whose offset is ``length``: what makes an entry's K/V cuttable."""
    cache = KVCache()
    cache.update_and_fetch(mx.zeros((1, 1, CAP, 4)), mx.zeros((1, 1, CAP, 4)))
    cache.offset = length
    return cache


def _prompt_cache(length: int, cuttable: bool, rng) -> list | None:
    """What an entry holds: dense K/V (cuttable), or one of the layouts that are not: the hybrid, a window, nothing."""
    if cuttable:
        return [_kv_cache(length)]
    kind = rng.randrange(3)
    if kind == 0:
        state = ArraysCache(size=2)
        state[0] = mx.zeros((1, 3, 4))
        state[1] = mx.zeros((1, 4))
        return [state, _kv_cache(length)]
    if kind == 1:
        window = RotatingKVCache(max_size=32)
        window.update_and_fetch(mx.zeros((1, 1, 16, 4)), mx.zeros((1, 1, 16, 4)))
        return [window]
    return None


def _manager(block_size: int) -> YunshuAPCManager:
    return YunshuAPCManager(
        num_blocks=64,
        block_size=block_size,
        overrides={"memory_max_gb": 1, "checkpoint_interval_tokens": 0},
        head_marker=None,
        prefill_alignment=64,
    )


def _store(m, ids, salt, cuttable, rng=random.Random(0)):  # noqa: B008
    """One RAM entry: its tokens, its salt, and a K/V that is or is not cuttable to a block."""
    key = _sequence_hash(ids, salt, m.block_size)
    m._exact_cache[key] = types.SimpleNamespace(
        extra_hash=salt,
        token_ids=ids,
        prompt_cache=_prompt_cache(len(ids), cuttable, rng),
    )
    return key


@pytest.mark.parametrize("seed", range(4))
def test_the_snapshot_answers_exactly_as_the_scan(seed):
    rng = random.Random(seed)
    checked = 0
    configs = 0
    for _ in range(CASES // 3):
        block_size = rng.choice((8, 16, 32))
        m = _manager(block_size)
        n = rng.randrange(40, CAP)
        base = tuple(rng.randrange(0, 50) for _ in range(n))
        # one conversation (every entry a prefix of the next) and some others, under two salts
        for _ in range(rng.randrange(0, 9)):
            length = rng.randrange(1, n + 1)
            _store(m, base[:length], 0, rng.random() < 0.5)
        for _ in range(rng.randrange(0, 5)):
            length = rng.randrange(1, n + 1)
            other = tuple(rng.randrange(0, 50) for _ in range(length))
            _store(m, other, rng.choice((0, 3)), rng.random() < 0.5)
        if not m._exact_cache:
            continue
        configs += 1
        # a prompt of this conversation, and one that shares nothing with it
        prompts = (base, tuple(rng.randrange(0, 50) for _ in range(n)))
        for prompt in prompts:
            for salt in (0, 3):
                for _ in range(6):
                    maximum = rng.randrange(0, len(prompt) + 1)
                    minimum = rng.randrange(0, max(1, maximum))
                    snapshot = m.probe_exact_snapshot(prompt, salt, len(prompt) - 1)
                    old = m.probe_exact_length(prompt, salt, maximum, minimum)
                    new = m.probe_exact_length(
                        prompt, salt, maximum, minimum, snapshot=snapshot
                    )
                    assert old == new, (seed, salt, maximum, minimum, old, new)
                    checked += 1
    # CASES configurations across the four seeds, each asked at several maxima, minima and salts
    assert configs >= CASES // 5, configs  # a few stores come up empty
    assert checked >= CASES * 4, checked


@pytest.mark.parametrize("seed", range(3))
def test_every_tier_is_asked_the_same_and_the_statistics_do_not_move(seed):
    """RAM, WARM and SSD together: the same length, the tier the restore would take, and the same
    counters afterwards — the snapshot may not change what may be restored."""
    rng = random.Random(1000 + seed)
    for _ in range(150):
        block_size = 16
        m = _manager(block_size)
        n = rng.randrange(60, 400)
        base = tuple(rng.randrange(0, 50) for _ in range(n))
        for _ in range(rng.randrange(1, 8)):
            _store(m, base[: rng.randrange(1, n + 1)], 0, rng.random() < 0.5)
        warm_table = [(rng.randrange(1, n), rng.randrange(1, 1000)) for _ in range(3)]
        disk_table = [(rng.randrange(1, n), rng.randrange(1, 1000)) for _ in range(3)]
        maximum = rng.randrange(1, n + 1)
        minimum = rng.randrange(0, maximum)

        counted = (m.stats.hits, m.stats.misses)
        before = FakeWarm(warm_table), FakeDisk(disk_table)
        m.warm, m.disk = before
        plain = m.probe_exact_length(base, 0, maximum, minimum)
        after = FakeWarm(warm_table), FakeDisk(disk_table)
        m.warm, m.disk = after
        snapshot = m.probe_exact_snapshot(base, 0, maximum)
        walked = m.probe_exact_length(base, 0, maximum, minimum, snapshot=snapshot)
        assert plain == walked
        # both asks went out with the same bounds: WARM and SSD keep their own search, asked once
        assert [a[:2] for a in before[0].asked] == [a[:2] for a in after[0].asked]
        assert before[1].asked == after[1].asked
        # and the counters of a probe are not part of it
        assert (m.stats.hits, m.stats.misses) == counted


def test_a_tier_that_moved_since_the_pass_is_not_answered_from_it():
    """The writer adds and eviction drops under the lock: a stale list must fall back to the scan."""
    m = _manager(16)
    base = tuple(range(1, 200))
    _store(m, base[:100], 0, True)
    _store(m, base[:150], 0, True)
    snapshot = m.probe_exact_snapshot(base, 0, 199)
    assert snapshot is not None
    assert m.probe_exact_length(base, 0, 199, 0, snapshot=snapshot) == 150
    # the writer added one: the count moved, so the list is not trusted and the scan answers
    _store(m, base[:120], 0, True)
    assert m.probe_exact_length(base, 0, 199, 0, snapshot=snapshot) == 150
    # eviction dropped the longest the list knew about: the scan answers with the next one, the list
    # would have answered 150 for a checkpoint that is no longer there
    m._exact_cache.pop(_sequence_hash(base[:150], 0, 16))
    assert m.probe_exact_length(base, 0, 199, 0, snapshot=snapshot) == 120


def test_a_store_that_evicts_another_conversation_is_seen():
    """A full tier: one entry of another salt goes, a longer one of this prompt comes, the size stays."""
    m = _manager(16)
    base = tuple(range(1, 300))
    _store(m, base[:64], 0, True)
    other = _store(m, base[:80], 3, True)
    snapshot = m.probe_exact_snapshot(base, 0, 298)
    m._exact_cache.pop(other)
    _store(m, base[:200], 0, True)
    assert m.probe_exact_length(base, 0, 298, 0) == 200
    assert m.probe_exact_length(base, 0, 298, 0, snapshot=snapshot) == 200
