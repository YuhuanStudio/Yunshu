"""SPEC-67 defect-1 retention (lead 16:3x): supersede keeps EXACTLY ONE older prefix per
conversation — the newest superseded one — while the conversation is inside the activity
guard (YUNSHU_APC_CONVERSATION_IDLE_S), so an edited conversation can fall back to a boundary
at or below the mismatch. Production 14:29:52: prompt 69571, tip 69354 diverging at 69180,
hit 0 — Qwen4 checkpoints carry prefix_trimmable: 0 (every production file verified), so a
diverged tip can never serve a trimmed boundary, and supersede had dropped the conversation's
older prefixes ("the conversation grew past them" — false after a mid-conversation edit).
After the bound the kept prefix falls back to normal eviction; retention is exemption from the
supersede drop only, never from the disk budget's LRU.

The tier-occupancy number these tests pin: retention adds exactly ONE indexed older checkpoint
per active conversation (the 3-turn conversation holds tip + 1 kept older = 2 entries; two
conversations hold 2+2). The kept entry is an old one — the disk budget's LRU takes it first
under pressure.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.apc_manager_support import _mgr  # noqa: E402

T1 = tuple(range(100))
T2 = tuple(range(200))
T3 = tuple(range(300))
U1 = tuple(range(500, 700))
U2 = tuple(range(500, 900))


class _SuperDisk:
    """The disk store's supersede contract: exact_prefixes_of + drop_exact + find_exact_prefix
    (the non-trimmable whole-match contract) + the meta accessors the retention's length test
    reads."""

    def __init__(self, indexed):
        self.indexed = dict(indexed)  # {hash: tokens tuple}
        self.dropped = []
        self._exact_index = {h: f"/fake/{h}" for h in indexed}

    def _exact_meta(self, h, path):
        st = self.indexed.get(h)
        if st is None:
            return None
        return (np.zeros(len(st), dtype=np.int32), 7, False)

    def exact_prefixes_of(self, tokens, extra_hash, exclude=None):
        out = []
        for h, st in self.indexed.items():
            if h == exclude:
                continue
            if len(st) < len(tokens) and st == tuple(tokens[: len(st)]):
                out.append(h)
        return out

    def find_exact_prefix(self, tokens, **kw):
        max_len = kw.get("max_prefix_tokens")
        max_len = len(tokens) - 1 if not max_len else min(len(tokens) - 1, int(max_len))
        min_len = int(kw.get("min_prefix_tokens") or 0)
        best = None
        for h, st in self.indexed.items():
            n = len(st)
            if min_len < n <= max_len and st == tuple(tokens[:n]):
                if best is None or n > best[1]:
                    best = (h, n)
        return best

    def drop_exact(self, h):
        if h in self.indexed:
            del self.indexed[h]
            self.dropped.append(h)
            return True
        return False


def _manager(indexed, born):
    mgr = _mgr()
    disk = _SuperDisk(indexed)
    mgr.disk = disk
    mgr._born.update(born)
    return mgr, disk


def test_the_newest_older_prefix_is_kept_while_the_conversation_is_active():
    mgr, disk = _manager({1: T1, 2: T2}, {1: 1, 2: 2})
    mgr._disk_superseded_by(2, T2, 7)
    assert disk.dropped == []  # nothing dropped: the one older prefix is kept
    assert 1 in disk.indexed  # the edited-fallback boundary survives
    assert len(mgr._supersede_kept) == 1
    kh, exp = next(iter(mgr._supersede_kept.values()))
    assert kh == 1 and exp > time.monotonic()


def test_a_later_supersede_replaces_it_exactly_one_per_conversation():
    mgr, disk = _manager({1: T1, 2: T2, 3: T3}, {1: 1, 2: 2, 3: 3})
    mgr._disk_superseded_by(2, T2, 7)
    mgr._disk_superseded_by(3, T3, 7)
    assert disk.dropped == [1]  # the older kept one is superseded by the newer
    assert 2 in disk.indexed and 3 in disk.indexed and 1 not in disk.indexed
    assert len(mgr._supersede_kept) == 1  # exactly ONE retention for the conversation
    assert next(iter(mgr._supersede_kept.values()))[0] == 2  # the newest superseded one


def test_other_conversations_retentions_stand():
    mgr, disk = _manager({1: T1, 2: T2, 3: U1, 4: U2}, {1: 1, 2: 2, 3: 3, 4: 4})
    mgr._disk_superseded_by(2, T2, 7)  # conversation X keeps T1
    mgr._disk_superseded_by(4, U2, 7)  # conversation Y keeps U1
    assert disk.dropped == []
    assert len(mgr._supersede_kept) == 2  # one per conversation
    assert {kh for kh, _ in mgr._supersede_kept.values()} == {1, 3}


def test_an_expired_retention_falls_back_to_normal_eviction():
    mgr, disk = _manager({1: T1, 2: T2}, {1: 1, 2: 2, 3: 3})
    mgr._disk_superseded_by(2, T2, 7)
    # the conversation went idle past the bound: the record expires
    kh, _ = next(iter(mgr._supersede_kept.items()))
    mgr._supersede_kept[kh] = (mgr._supersede_kept[kh][0], time.monotonic() - 1)
    # a later turn of ANOTHER conversation supersedes: the expired record is purged, and the
    # expired entry is an ordinary candidate (dropped when a newer one is kept)
    mgr._disk_superseded_by(3, T3, 7)
    assert 1 in disk.dropped or 1 not in disk.indexed  # no special protection stands
    assert (
        len(mgr._supersede_kept) == 1
    )  # the expired record is gone; the new one stands


def test_the_edit_then_fallback_shape():
    """Lead's shape: the conversation stores T1 then T2 (T1 kept); the client EDITS mid-T2 —
    the prompt diverges at 150 and grows to 250. T2 can never serve (diverged, non-trimmable);
    the kept T1 is the longest stored boundary at or below the mismatch — the selection serves
    it (whole-exact acceptance, defect-3's fix)."""
    mgr, disk = _manager({1: T1, 2: T2}, {1: 1, 2: 2})
    mgr._disk_superseded_by(2, T2, 7)
    assert 1 in disk.indexed  # the fallback boundary exists
    prompt = list(T2)
    prompt[150] = 777  # the edit inside T2
    prompt += list(range(200, 250))
    policy = (id(mgr), 16, 0, 0, frozenset(), 0)
    best, ram_best = mgr._canonical_bounds(tuple(prompt), 7, len(prompt) - 1, 0, policy)
    assert best == len(T1)  # the kept older prefix is the served boundary (100)
    assert ram_best == 0  # nothing in RAM (this is the SSD fallback shape)


def test_the_kept_entry_is_the_occupancy_bound():
    """The tier-occupancy number for READY: a 3-turn conversation holds tip + exactly one kept
    older prefix (2 indexed entries), and the kept one is the OLDEST — the disk LRU's first
    candidate under pressure."""
    mgr, disk = _manager({1: T1, 2: T2, 3: T3}, {1: 1, 2: 2, 3: 3})
    mgr._disk_superseded_by(2, T2, 7)
    mgr._disk_superseded_by(3, T3, 7)
    assert sorted(disk.indexed) == [2, 3]  # tip + one kept older; T1 dropped
    assert (
        len(disk.indexed) == 2
    )  # occupancy: exactly one extra per active conversation
