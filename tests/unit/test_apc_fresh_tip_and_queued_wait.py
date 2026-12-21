"""SPEC-66 Stage B: the fresh-tip eviction guard, the queued-prefix wait, and the restore
re-birth fix (lead 02:4x scope).

The production pin (12-19 22:32 → 12-20 01:01): three concurrent agent conversations stored
their tips every turn with 0 hits while cached_tokens stayed pinned — the tips never diverged
(token-exact chains on the SSD tier) but the lookup never saw them: the RAM tier evicted the
fresh tip within ~1 s while the other conversations churned the shared budget, and the tip's
normal write-behind persist landed after the next request's probe. The three fixes under test:

1. ObservedCache.popitem(last=False) takes the first UNPROTECTED key — a conversation's newest
   checkpoint (active within YUNSHU_APC_CONVERSATION_IDLE_S of its last store or exact
   serve — SPEC-67 B2 activity semantics) is the LAST thing budget eviction takes;
   when everything is protected the front goes anyway (the loop always makes progress).
2. A long lookup waits — bounded by a budget derived from the tokens the hit saves — for the
   queued write-behind writes whose tokens are a prefix of the prompt beyond what RAM covers.
3. _note_disk_hit records the restore generation SEPARATELY from the store birth: a restore no
   longer re-births an old entry into supersede protection, so a restored older prefix is
   retired when a newer checkpoint covers it.
"""

from __future__ import annotations

import queue
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.apc_manager_support import _cache, _mgr  # noqa: E402
from yunshu_engine.apc_manager import (  # noqa: E402
    SpillDiskStore,
)
from yunshu_engine.cache_observation import Observation, ObservedCache  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


# --- 1. the fresh-tip eviction guard -----------------------------------------------------------


def _entry(tokens):
    return SimpleNamespace(token_ids=tuple(tokens), extra_hash=0, prompt_cache=[])


def test_popitem_takes_the_first_unprotected_key_not_the_front():
    cache = ObservedCache(Observation())
    cache["fresh"] = _entry([1])
    cache["old"] = _entry([2])
    cache["newest"] = _entry([3])
    protected = {"fresh", "newest"}
    cache.protect = lambda k: k in protected
    key, _ = cache.popitem(last=False)
    assert (
        key == "old"
    )  # the front ("fresh") is protected; the unprotected one goes first
    assert list(cache) == ["fresh", "newest"] or list(cache) == ["newest", "fresh"]


def test_popitem_with_everything_protected_still_makes_progress():
    cache = ObservedCache(Observation())
    cache["a"] = _entry([1])
    cache["b"] = _entry([2])
    cache.protect = lambda k: True
    key, _ = cache.popitem(last=False)
    assert (
        key == "a"
    )  # last resort: the front goes (the eviction loop's target stays reachable)
    assert len(cache) == 1


def test_popitem_last_true_is_untouched_by_the_guard():
    cache = ObservedCache(Observation())
    cache["a"] = _entry([1])
    cache["b"] = _entry([2])
    cache.protect = lambda k: k == "a"
    key, _ = cache.popitem(last=True)
    assert key == "b"


def test_a_guard_failure_never_breaks_eviction():
    cache = ObservedCache(Observation())
    cache["a"] = _entry([1])
    cache["b"] = _entry([2])

    def boom(_key):
        raise RuntimeError("advisory only")

    cache.protect = boom
    key, _ = cache.popitem(last=False)
    assert key == "a"


def test_manager_records_and_ages_fresh_tips():
    m = _mgr()
    m._note_fresh_tip(12345)
    assert m._is_fresh_tip(12345) is True
    assert m._is_fresh_tip(99999) is False
    # age the record past the registered conversation idle bound: the guard stops protecting it
    from yunshu_engine import settings

    bound = float(settings.get("YUNSHU_APC_CONVERSATION_IDLE_S"))
    m.__dict__["_fresh_tips"][12345] = time.monotonic() - bound - 1
    assert m._is_fresh_tip(12345) is False


def test_a_tip_aged_within_the_conversation_bound_stays_protected():
    """SPEC-67 B2: production turn gaps run 3-17 minutes (post-deploy serve_log 12-20) — a tip
    5 minutes old (the old 120 s store-freshness window aged it out) stays protected inside the
    registered conversation idle bound."""
    m = _mgr()
    m._note_fresh_tip(12345)
    m.__dict__["_fresh_tips"][12345] = time.monotonic() - 300
    assert m._is_fresh_tip(12345) is True


def test_a_served_entry_refreshes_its_activity(monkeypatch):
    """SGLang lock_ref liveness: an exact serve refreshes the conversation's activity, so the
    bound counts from the last TURN — a tip aged past the bound is protected again once served."""
    from yunshu_engine import settings

    bound = float(settings.get("YUNSHU_APC_CONVERSATION_IDLE_S"))
    ids = list(range(1000))
    m = _mgr()
    m.store_exact_cache(ids, _cache(1000), extra_hash=7)
    key = next(iter(m._exact_cache))
    m.__dict__["_fresh_tips"][key] = time.monotonic() - bound - 100
    assert m._is_fresh_tip(key) is False  # aged past the bound
    monkeypatch.setattr(m, "_lookup_exact_cache", lambda *a, **k: (None, 1000))
    m.lookup_exact_cache(ids, extra_hash=7)
    assert m._is_fresh_tip(key) is True  # the serve refreshed the activity


def test_the_exact_cache_is_wired_to_the_guard():
    m = _mgr()
    # bound methods compare equal (same instance + function), not identical
    assert m._exact_cache.protect == m._is_fresh_tip


# --- 2. the queued-prefix wait -------------------------------------------------------------------


def _disk_with_queue(items):
    disk = object.__new__(SpillDiskStore)
    disk._q = queue.Queue()
    for it in items:
        disk._q.put_nowait(it)
    return disk


def _item(tokens, extra=0, ev=None):
    payload = SimpleNamespace(token_ids=tuple(tokens), extra_hash=extra)
    return ("shard", [1], payload, ev or threading.Event(), len(tokens) * 4)


def test_queued_useful_writes_selects_only_what_the_prompt_extends():
    prompt = list(range(500))
    ev_match = threading.Event()
    ev_other_ns = threading.Event()
    ev_short = threading.Event()
    diverged = list(range(300))
    diverged[150] = 777  # same length as the prefix run, one wrong token inside
    ev_diverged = threading.Event()
    disk = _disk_with_queue(
        [
            _item(list(range(300)), 0, ev_match),  # same ns, prefix, longer than min
            _item(list(range(300)), 7, ev_other_ns),  # different namespace
            _item(list(range(100)), 0, ev_short),  # not beyond what RAM covers
            _item(diverged, 0, ev_diverged),  # not a prefix of the prompt
        ]
    )
    got = disk.queued_useful_writes(prompt, 0, min_tokens=200)
    assert [n for n, _ in got] == [300]
    assert got[0][1] is ev_match
    # lead 09:5x: a write longer than the lookup's own need cannot serve its hit -- not waited
    got = disk.queued_useful_writes(prompt, 0, min_tokens=200, max_tokens=250)
    assert got == []


def test_wait_for_writes_is_bounded():
    disk = _disk_with_queue([])
    done = threading.Event()
    done.set()
    pending = threading.Event()
    t0 = time.monotonic()
    _ms, still = disk.wait_for_writes([done, pending], timeout_s=0.3)
    elapsed = time.monotonic() - t0
    assert still == 1  # the unset event is reported as still in flight
    assert elapsed < 2.0  # the bound held (0.3 s + slack), not until forever


def test_wait_scoped_waits_the_union_of_handoff_and_prefix_events():
    # lead 08:4x: ONE bounded wait over the handoff files (SPEC-65b Q1's marks) plus the
    # queued prefix writes (SPEC-66) — both event sources, one deadline
    disk = _disk_with_queue([])
    handoff_done = threading.Event()
    handoff_done.set()
    prefix_done = threading.Event()
    disk.__dict__["_handoff"] = (
        threading.Lock(),
        {77: (1024, 300, handoff_done)},
    )
    t0 = time.monotonic()
    ms, still = disk.wait_scoped([77], [(300, prefix_done)], timeout_s=0.3)
    assert still == 1  # the prefix write has not landed; the bound held
    assert time.monotonic() - t0 < 2.0
    prefix_done.set()
    ms, still = disk.wait_scoped([77], [(300, prefix_done)], timeout_s=0.3)
    assert still == 0  # both sources finished behind the hit


# --- 3. the restore re-birth fix ------------------------------------------------------------------


def test_note_disk_hit_records_a_restore_separately_from_the_store_birth():
    m = _mgr()
    m._generation = 7
    tokens = list(range(200))
    key = m._note_disk_hit(tokens, 200, 0)
    assert key not in m._born  # a restore must NOT re-birth into supersede protection
    assert m.__dict__["_restore_births"].get(key) == 7


def test_a_restored_old_prefix_is_retired_when_a_newer_checkpoint_covers_it():
    m = _mgr()
    m._generation = 8
    tokens = list(range(200))
    old_key = m._note_disk_hit(tokens, 200, 0)  # restored at generation 8
    assert old_key in m.__dict__["_restore_births"]
    dropped: list = []
    lengths = {old_key: 200, 999: 201, 1000: 202}

    class FakeDisk:
        def __init__(self, indexed):
            self._indexed = list(indexed)
            self._exact_index = {h: f"/fake/{h}" for h in indexed}

        def _exact_meta(self, h, path):
            return (np.zeros(lengths[h], dtype=np.int32), 0, False)

        def exact_prefixes_of(self, t, extra_hash, exclude=None):
            return [h for h in self._indexed if h != exclude]

        def drop_exact(self, h):
            self._indexed.remove(h)
            dropped.append(h)
            return True

    m.disk = FakeDisk([old_key])
    m._generation = 9
    m._born[999] = 9  # the new checkpoint's store birth
    m._disk_superseded_by(999, tokens + [1], 0)
    # SPEC-67 defect-1 retention (lead 16:3x): the newest superseded older prefix is KEPT while
    # the conversation is inside the activity guard — the edited-fallback boundary. The restore
    # record still grants no PERMANENT protection: the supersede chain retires it.
    assert dropped == []
    assert m.__dict__["_supersede_kept"][999][0] == old_key

    # a newer checkpoint supersedes: the retention is REPLACED by the newer one, and the
    # restored old prefix is retired (the protection was the bounded retention, not a rebirth)
    m.disk = FakeDisk([old_key, 999])
    m._generation = 10
    m._born[1000] = 10
    m._disk_superseded_by(1000, tokens + [1, 2], 0)
    assert dropped == [old_key]
    assert m.__dict__["_supersede_kept"][1000][0] == 999


def test_an_external_file_is_still_kept():
    m = _mgr()
    dropped: list = []

    class FakeDisk:
        def exact_prefixes_of(self, t, extra_hash, exclude=None):
            return [222]

        def drop_exact(self, h):
            dropped.append(h)
            return True

    m.disk = FakeDisk()
    m._generation = 9
    m._born[999] = 9
    m._disk_superseded_by(999, list(range(200)) + [1], 0)
    assert dropped == []  # never stored or restored here: it may serve another session
