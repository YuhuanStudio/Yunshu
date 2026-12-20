"""SPEC-66 (lead 04:4x): the final checkpoint of a reference_only request is no longer DROPPED
at flush — the ordinary store runs instead (the manager's eviction takes older UNPROTECTED
entries first, write-behind to SSD, which keeps the memory protection intact). The tip is the
single most valuable checkpoint: the conversation's next turn needs it. Only a store refusal
drops it, and that is counted/logged. No reservation at admission: that taxes every request
for the rare case.

The repro that motivated this (s66-repro3-base/-fix): three concurrent loops pinned at turn 4
because turn-3's tips were dropped here ("no reference snapshot and no room for a copy" — the
admission declined the copy's room and a hit row's restore_point declines the reference
capture), while cached_tokens stayed pinned on turn-2's tips.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")

from yunshu_engine import engagement  # noqa: E402
from yunshu_engine.round_driver.driver import RoundDriver  # noqa: E402

_DROP = "apc_store_dropped_reference_unavailable"


def _row_and_me(store_result: bool):
    class _APC:
        def __init__(self):
            self.stored = []

        def store_checkpoint(self, ids, caches, *, extra_hash=0, **kw):
            self.stored.append(tuple(ids))
            return store_result

    apc = _APC()
    row = SimpleNamespace(
        req=SimpleNamespace(cache_store=True, ids=list(range(16)), reference_only=True),
        apc=apc,
        cache=[object()],
        mtp_cache=None,
        salt=b"",
        ckpts=[16],
        reference_point=None,
        restore_point=object(),  # a hit row: the reference capture declines → the fall-through case
    )
    me = SimpleNamespace(
        _store_window=lambda r, e: None,
        _reference_capture=lambda r, e: False,
        layer=SimpleNamespace(apc_view=lambda c: c),
        _deferred_apcs=[],
        rows=[row],
    )
    return row, me, apc


def test_reference_only_final_checkpoint_is_stored_not_dropped():
    row, me, apc = _row_and_me(True)
    before = engagement._counts.get(_DROP, 0)
    RoundDriver._store_checkpoint(me, row, 16)
    # the tip is stored: the next turn's lookup can hit it (no drop, no count)
    assert apc.stored == [tuple(range(16))]
    assert engagement._counts.get(_DROP, 0) == before


def test_a_store_refusal_is_the_one_drop_and_it_is_counted():
    row, me, apc = _row_and_me(False)
    before = engagement._counts.get(_DROP, 0)
    RoundDriver._store_checkpoint(me, row, 16)
    # the store was still attempted (eviction-first room-making); only its refusal drops
    assert apc.stored == [tuple(range(16))]
    assert engagement._counts.get(_DROP, 0) == before + 1
