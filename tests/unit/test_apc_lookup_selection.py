"""SPEC-67 defect 3: an exact full-prefix tip wins the canonical selection (lead 15:2x ruling).

Production 12-20 12:37:59: a RAM-resident 193856-token FULL-prefix reference tip lost to an
older on-grid SSD entry (184635) because the canonical grid's ``allowed(n)`` rejected the tip —
the previous turn's checkpoint cut is not necessarily a message/turn boundary of the NEW
prompt's rendering. And 12:37:47: the 190592 SSD tip was off the grid too and the lookup
served 184635. The rule: a strict token-prefix entry is an EXACT restore (the enforcement
kwargs pin the lookup to it; the standing slot already resumes in place from arbitrary
offsets) — the grid picks cuttable positions among PARTIAL/trim candidates and must not
reject an exact one. A trimmed SSD hit (match length < the stored entry's length) keeps the
grid: its resume point is a partial-cut position.
"""

from __future__ import annotations

import threading

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.apc_manager_support import _cache, _mgr  # noqa: E402
from yunshu_engine import apc_manager  # noqa: E402

L_TIP = (
    100_005  # the conversation's newest checkpoint: off the grid (not stride-aligned,
)
L_OLD = 100_000  # not in the semantic set) but a FULL prefix of the prompt
PROMPT = list(range(L_TIP + 500))


def _policy(mgr, semantic=(L_OLD,)):
    return (id(mgr), 16, 0, 0, frozenset(semantic), 0)


def _manager_with_tip(mgr):
    mgr.store_exact_cache(PROMPT[:L_TIP], _cache(L_TIP), extra_hash=7)
    return mgr


def test_an_off_grid_full_prefix_tip_wins_over_an_on_grid_older_entry():
    """The production shape: the RAM tip is a full prefix but off the NEW rendering's grid;
    the grid used to reject it and the lookup served nothing (or an older on-grid entry)."""
    mgr = _manager_with_tip(_mgr())
    best, ram_best = mgr._canonical_bounds(
        tuple(PROMPT), 7, len(PROMPT) - 1, 0, _policy(mgr)
    )
    assert best == L_TIP
    assert ram_best == L_TIP  # the wait scoping sees what RAM can serve exactly


def test_with_no_prefix_entry_the_grid_rules_unchanged():
    mgr = _mgr()
    best, ram_best = mgr._canonical_bounds(
        tuple(range(5_000)), 7, 4_999, 0, _policy(mgr)
    )
    assert best == 0 and ram_best == 0


def test_an_on_grid_tip_and_an_off_grid_tip_both_win_by_length():
    """The grid never OVERRIDES length: the longest exact prefix is served whichever tier
    holds it and whatever its grid status."""
    mgr = _manager_with_tip(_mgr())
    # tip ON the grid as well: same answer
    best, _ = mgr._canonical_bounds(
        tuple(PROMPT), 7, len(PROMPT) - 1, 0, _policy(mgr, semantic=(L_OLD, L_TIP))
    )
    assert best == L_TIP


# --- the SSD scan: exact hits bypass the grid, trimmed hits keep it -----------------------------


def _disk_with(hit, stored_len):
    disk = object.__new__(apc_manager.SpillDiskStore)
    disk.__dict__["_handoff"] = (threading.Lock(), {})
    disk._exact_index = {7: "/nonexistent/checkpoint"}
    disk._exact_meta = lambda h, path: (np_zeros(stored_len), 7, False)
    disk.find_exact_prefix = hit
    return disk


def np_zeros(n):
    import numpy as np

    return np.zeros(n, dtype=np.int32)


def test_an_off_grid_exact_ssd_hit_is_served():
    """n == the stored entry's length: the entry restores WHOLE — the grid must not reject
    it (prod 12:37:47: the off-grid 190592 SSD tip lost to the older on-grid 184635)."""
    mgr = _mgr()
    calls = []

    def find(tokens, **kw):
        calls.append(kw.get("min_prefix_tokens"))
        return (
            7,
            L_TIP,
        )  # the tip, off the grid, exact (stored length == match length)

    mgr.disk = _disk_with(find, L_TIP)
    best, ram_best = mgr._canonical_bounds(
        tuple(PROMPT), 7, len(PROMPT) - 1, 0, _policy(mgr)
    )
    assert best == L_TIP
    assert ram_best == 0  # RAM holds nothing; the SSD scan found the tip


def test_an_off_grid_trimmed_hit_keeps_the_grid_fallback():
    """A trimmed hit (match < stored length) restores a PARTIAL checkpoint at a cut position —
    the grid's rule stands: an off-grid trim falls back to the previous allowed point."""
    mgr = _mgr()

    def find(tokens, **kw):
        # the real scan bounds by max_prefix_tokens=limit (the lower bound stays at best):
        # the first call (limit=maximum) offers the trimmed off-grid candidate; once the
        # fallback drops the limit below the tip, the on-grid older entry is the best left.
        if (kw.get("max_prefix_tokens") or 0) >= L_TIP:
            return (
                7,
                L_TIP - 1,
            )  # a trimmed off-grid candidate (100004, stored length 100005)
        return (8, L_OLD)

    mgr.disk = _disk_with(
        find, L_TIP
    )  # stored length 100005 != match 100004 -> trimmed
    best, _ = mgr._canonical_bounds(tuple(PROMPT), 7, len(PROMPT) - 1, 0, _policy(mgr))
    assert (
        best == L_OLD
    )  # the trimmed off-grid hit was NOT served; the grid fallback won
