"""The prefix caches of all loaded models share one RAM budget (B-115)."""

from __future__ import annotations

import itertools
import threading

import pytest

from yunshu_engine import apc_manager as am
from yunshu_engine import settings
from yunshu_engine.memory_ledger import Kind, MemoryLedger

GB = 1 << 30
IDLE_S = 1800.0


class Cache:
    """What the ledger knows of a prefix cache."""

    def __init__(self, ledger, name, ceiling, held=0):
        self.name, self.ceiling, self.held = name, ceiling * GB, held * GB
        self.ledger = ledger
        ledger.share_cache_budget(
            name, lambda: self.ceiling, lambda: self.held, self.shed_to
        )

    def shed_to(self, nbytes):
        self.held = min(self.held, nbytes)

    def limit(self):
        shared = self.ledger.cache_limit(self.name)
        return self.ceiling if shared is None else min(self.ceiling, shared)

    def store(self, gb):
        """As the cache does: claim, then its own oldest entries go for what is over its limit."""
        self.ledger.claim_cache(self.name, self.held + gb * GB)
        self.held = min(self.held + gb * GB, self.limit())


@pytest.fixture
def now():
    return [0.0]


@pytest.fixture
def ledger(monkeypatch, now):
    values = {"YUNSHU_APC_MEMORY_GB": None, "YUNSHU_APC_CONVERSATION_IDLE_S": IDLE_S}
    real = settings.get
    monkeypatch.setattr(
        settings, "get", lambda n: values[n] if n in values else real(n)
    )
    monkeypatch.setattr(am, "total_memory_bytes", lambda: 128 * GB)
    it = MemoryLedger(clock=lambda: now[0])
    it.values = values
    it.reserve(
        "w", Kind.WEIGHTS, 60 * GB
    )  # leaves 26 GB, so the largest cache alone sets the budget
    return it


def test_a_model_alone_has_what_it_had(ledger):
    one = Cache(ledger, "a", 30, held=12)
    assert ledger.cache_limit("a") is None and one.limit() == 30 * GB
    one.store(4)
    assert one.held == 16 * GB


@pytest.mark.parametrize("n, weights", itertools.product([2, 3, 5], [0, 60, 120]))
def test_the_hot_tier_in_front_of_the_ssd_stays_whole(ledger, n, weights):
    """The default. However many models and however little is left beside them, nobody waits longer than before."""
    ledger.reserve("more", Kind.WEIGHTS, weights * GB)
    caches = [Cache(ledger, str(i), 1, held=1) for i in range(n)]
    for c in caches:
        c.store(1)
    assert [c.limit() for c in caches] == [GB] * n
    assert [c.held for c in caches] == [GB] * n


def test_without_an_ssd_two_models_no_longer_take_twice_the_room(ledger):
    a, b = Cache(ledger, "a", 30), Cache(ledger, "b", 30)
    for _ in range(20):
        a.store(3)
        b.store(3)
    assert a.held + b.held <= 30 * GB  # as much as the larger one alone; it was 60
    assert a.held == b.held == 15 * GB


def test_what_one_does_not_use_the_other_may(ledger):
    a, b = Cache(ledger, "a", 30), Cache(ledger, "b", 30, held=2)
    for _ in range(20):
        a.store(3)
    assert b.held == 2 * GB and a.held == 28 * GB
    b.store(6)  # it wants its part now
    assert b.held == 8 * GB and a.held == 22 * GB


def test_a_cache_without_a_conversation_gives_all_and_goes_first(ledger, now):
    old, busy = Cache(ledger, "old", 30, held=12), Cache(ledger, "busy", 30, held=9)
    me = Cache(ledger, "me", 30)
    now[0] = IDLE_S + 1
    busy.store(1)
    assert old.held == 12 * GB  # there was room
    me.store(19)
    assert (old.held, busy.held, me.held) == (GB, 10 * GB, 19 * GB)
    me.store(11)
    assert (old.held, busy.held, me.held) == (0, 10 * GB, 20 * GB)


def test_the_setting_is_the_total(ledger):
    ledger.values["YUNSHU_APC_MEMORY_GB"] = 16.0
    a, b = Cache(ledger, "a", 16), Cache(ledger, "b", 16)
    for _ in range(10):
        a.store(4)
        b.store(4)
    assert a.held + b.held == 16 * GB


def test_an_unloaded_model_leaves_the_budget(ledger):
    a = Cache(ledger, "a", 30)
    Cache(ledger, "b", 30, held=15)
    assert a.limit() == 15 * GB
    ledger.unregister_source("b")
    assert a.limit() == 30 * GB


def test_two_claims_at_once_do_not_wait_for_each_other(ledger):
    a, b = Cache(ledger, "a", 30, held=30), Cache(ledger, "b", 30, held=30)
    inside, go = threading.Event(), threading.Event()

    def slow(nbytes):
        inside.set()
        assert go.wait(5)
        b.held = min(b.held, nbytes)

    ledger._shares["b"].shed_to = slow
    first = threading.Thread(target=a.store, args=(1,))
    first.start()
    assert inside.wait(5)
    b.ledger.claim_cache("b", 31 * GB)  # returns although the first claim is not over
    go.set()
    first.join(5)
    assert not first.is_alive() and a.held + b.held <= 30 * GB


# --- the real cache ----------------------------------------------------------------------------------------------


def _manager(max_gb):
    return am.YunshuAPCManager(
        num_blocks=4, block_size=16, overrides={"memory_max_gb": max_gb}
    )


def _store(mgr, first, n=4096):
    import mlx.core as mx
    from mlx_vlm.models.cache import KVCache

    cache = KVCache()
    cache.keys = mx.ones((1, 4, n, 64), dtype=mx.bfloat16) * first
    cache.values = mx.ones((1, 4, n, 64), dtype=mx.bfloat16)
    cache.offset = n
    mx.eval(cache.keys, cache.values)
    ids = tuple(range(first * 100_000, first * 100_000 + n))
    assert mgr.store_exact_cache(ids, [cache])
    return ids


def test_real_caches_share_the_budget(ledger, monkeypatch):
    """Two real managers with real entries: the idle one gives, and what is left in both is still served."""
    pytest.importorskip("mlx.core")
    monkeypatch.setattr(am.YunshuAPCManager, "_memory_headroom", lambda self: 64 * GB)
    a, b = _manager(1), _manager(1)
    for name, m in (("a", a), ("b", b)):
        ledger.share_cache_budget(
            name, lambda m=m: m._own_max_bytes, lambda m=m: m.held_bytes, m.shed_to
        )
        m.shared_limit = lambda name=name: ledger.cache_limit(name)
        m.shared_claim = lambda n, name=name: ledger.claim_cache(name, n)
    kept = [_store(b, i) for i in (1, 2)]
    one = b.held_bytes // 2
    assert b.held_bytes == b.resident_bytes() > 0
    # a budget of three entries in all
    a.memory_max_bytes = b.memory_max_bytes = 3 * one
    monkeypatch.setattr(ledger, "_cache_pool", lambda shares: 3 * one)
    mine = _store(a, 7)
    assert (a.held_bytes, b.held_bytes) == (one, 2 * one)  # it fits
    _store(a, 8)
    assert (a.held_bytes, b.held_bytes) == (2 * one, one)  # b was over its half
    assert (
        b.lookup_exact_cache([*kept[1], 9])[1] == 4096
    )  # the newer one is still served
    assert a.lookup_exact_cache([*mine, 9])[1] == 4096
    _store(a, 10)
    assert a.held_bytes + b.held_bytes <= 3 * one and b.held_bytes == one
