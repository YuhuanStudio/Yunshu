"""``_last_hit`` is one manager-level slot — "what the last request restored" — that every coordinator
reads when it plans its own checkpoints. Its sibling reads (the retry anchor and the shared-anchor
donor) require the slot's extra_hash to equal the reading request's; ``_hit_len`` matched tokens only,
and ``retract_lookup`` took a refused restore's stats back but left the refused hit in the slot.
Three ownership rules are pinned here (SPEC-22 item 3); the first two fail on main:
- a request plans against a hit written under its own salt only (two conversations that share
  prompt tokens do not trim each other's checkpoint plan),
- a request whose lookup never ran consumes nothing (no lookup, no cut), and
- a retracted restore — the acceptance check refused it, it served nothing — leaves no claim behind.
The damage either rule prevents is a lost off-grid tail checkpoint (the next turn of that conversation
re-prefills from an older grid point — the Flash-Next 30K shape), not wrong output.
"""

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


def test_a_follow_up_is_cut_only_by_a_hit_of_its_own_salt():
    """Conversation A restored 4900 tokens of its decode cache (salt 7). Conversation B shares the
    prompt tokens but its own lookup ran under salt 9: B's plan keeps the cold tail checkpoint.
    On main the tokens-only match trims B's plan by A's hit."""
    manager = _mgr(prefill_stride=2048, prefill_grid=GRID)
    ids = list(range(5000))
    manager._last_hit = (tuple(ids[:4900]), 7)
    b = _coordinator(manager)
    b._lookup_extra = (
        9  # B's own lookup ran under salt 9 (what the driver's row salt records)
    )
    # B: the cold plan survives another conversation's hit
    assert b.checkpoint_lengths(ids, set()) == [2048, 4096, 4999]
    # control: A itself (its lookup ran under salt 7) is still cut by its own hit — the
    # follow-up feature lives
    a = _coordinator(manager)
    a._lookup_extra = 7
    assert a.checkpoint_lengths(ids, set()) == [2048, 4096]


def test_a_plan_that_follows_no_lookup_consumes_nothing():
    """The slot outlives requests by design (the retry anchors read it); a coordinator whose own
    lookup never ran has restored nothing, so its plan is the cold plan. On main the stale slot
    cuts this plan by the previous request's hit length."""
    manager = _mgr(prefill_stride=2048, prefill_grid=GRID)
    ids = list(range(5000))
    manager._last_hit = (tuple(ids[:4900]), 7)
    # no lookup ran on this coordinator: _lookup_extra was never recorded
    assert _coordinator(manager).checkpoint_lengths(ids, set()) == [2048, 4096, 4999]


def test_the_lookup_records_the_salt_it_ran_under():
    """The ownership record is written by the real lookup path: a restore at salt 7 records 7, and
    the request's plan then consumes a hit of salt 7 only."""
    manager = _mgr(prefill_stride=2048, prefill_grid=GRID)
    c = _coordinator(manager)
    ids = list(range(1057))
    c.checkpoint_lengths(ids, set())
    assert manager.store_exact_cache(ids[:1056], _cache(1056), extra_hash=7)
    hit = c.lookup(
        ids,
        extra_hash=7,
        safe_lookup_min=0,
        suffix_is_text_only=lambda _: True,
        prefix_has_media=lambda _: False,
    )
    assert hit is not None and hit["prefix_len"] == 1056
    assert c._lookup_extra == 7


def test_a_retracted_restore_leaves_nothing_behind():
    """The coordinator's acceptance check refuses a restore and takes its stats back; the shared
    slot must not still claim it, or the refused request's own plan is trimmed by a hit it never
    got. On main retract_lookup rolls the stats back and leaves the slot."""
    manager = _mgr(prefill_stride=2048, prefill_grid=GRID)
    ids = list(range(5000))
    manager._last_hit = (tuple(ids[:4900]), 7)  # what the last lookup restored
    c = _coordinator(manager)
    c._lookup_extra = 7  # the requesting row's own lookup ran under this salt
    manager.retract_lookup(
        4900
    )  # the coordinator refused that restore: it served nothing
    assert manager._last_hit is None
    assert c.checkpoint_lengths(ids, set()) == [2048, 4096, 4999]
