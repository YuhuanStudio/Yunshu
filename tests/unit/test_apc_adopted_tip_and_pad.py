"""An adopted tip survives a cancelled turn and is not pinned by the lookup's undo record; the reference pad happens only when
it fits (R2-MEMORY M3, M6, M7). Real ``ArraysCache`` and Qwen4 ``QSAKVCache``."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_vlm.models.cache import ArraysCache  # noqa: E402
from mlx_vlm.models.qwen4_exp.language import QSAKVCache  # noqa: E402

from tests.support.apc_manager_support import _mgr  # noqa: E402
from yunshu_engine import engagement  # noqa: E402
from yunshu_engine.round_driver.driver import (  # noqa: E402
    REFERENCE_HEADROOM_TOKENS,
    RoundDriver,
    _affordable_headroom,
)

PREFIX = 32


def _row_caches():
    rec = ArraysCache(2)
    rec.cache = [mx.ones((1, 4, 8)), mx.ones((1, 2, 3))]
    qsa = QSAKVCache()
    qsa.keys = mx.concatenate(
        [mx.ones((1, 2, PREFIX, 4)), mx.zeros((1, 2, 32, 4))], axis=2
    )
    qsa.values = mx.array(qsa.keys)
    qsa.offset = PREFIX
    qsa.index_keys = mx.ones((1, PREFIX, 4))
    qsa.index_position_ids = mx.ones((1, PREFIX))
    return [rec, qsa]


class _Store:
    def __init__(self, **manager):
        self.manager = SimpleNamespace(**manager)
        self.stored = None

    def defer_reference_checkpoint(self, ids, cache, extra_hash=0):
        self.stored = (tuple(ids), cache)
        return True

    def flush_deferred_checkpoints(self):
        pass


def _capture(row, caches):
    driver = SimpleNamespace()
    captured, heads, targets = RoundDriver._capture_point(driver, row, PREFIX, caches)
    return (PREFIX, captured, heads, targets, "end")


def test_the_republished_tip_is_the_state_at_the_adopted_length():
    caches = _row_caches()
    rec, qsa = caches
    store = _Store()
    row = SimpleNamespace(
        apc=store, mtp_cache=None, req=SimpleNamespace(ids=list(range(48))), salt=1
    )
    row.reference_point = _capture(row, caches)
    # the row runs on: states assigned into its list, rows written past the prefix, the indexer grows
    rec[0] = mx.full((1, 4, 8), 5.0) + 0
    rec[1] = mx.full((1, 2, 3), 5.0) + 0
    qsa.keys[..., PREFIX : PREFIX + 4, :] = mx.full((1, 2, 4, 4), 9.0)
    qsa.values[..., PREFIX : PREFIX + 4, :] = mx.full((1, 2, 4, 4), 9.0)
    qsa.offset = PREFIX + 4
    qsa.index_keys = mx.concatenate([qsa.index_keys, mx.full((1, 4, 4), 9.0)], 1)
    RoundDriver._republish_reference(SimpleNamespace(), row, caches)
    ids, stored = store.stored
    assert ids == tuple(range(PREFIX))
    s_rec, s_qsa = stored
    assert float(s_rec.cache[0].max()) == 1.0 and float(s_rec.cache[1].max()) == 1.0
    assert s_qsa.offset == PREFIX and s_qsa.index_keys.shape[1] == PREFIX
    assert float(s_qsa.keys[..., : s_qsa.offset, :].max()) == 1.0


@pytest.mark.parametrize("finished", [False, True])
def test_the_tip_goes_back_only_when_the_row_did_not_finish(finished):
    caches = _row_caches()
    republished = []
    row = SimpleNamespace(
        apc=None, mtp_cache=None, req=SimpleNamespace(ids=list(range(48))), salt=1
    )
    row.adopted_point = _capture(row, caches)
    row.reference_point, row.finished, row.cache = None, finished, caches
    row.generated, row.slot, row.ngram, row.adapter_bank = 0, None, None, None
    row.faulted = False
    driver = SimpleNamespace(
        head=None,
        rows=[],
        batch=None,
        finish_hook=None,
        recovery=SimpleNamespace(drop=lambda handle: [], room=0, saw=lambda exc: None),
        copy_rows=SimpleNamespace(drop=lambda rows: None),
        _lazy_ids={},
        _pending_heads={},
        dflash=None,
        layer=SimpleNamespace(
            caps=SimpleNamespace(per_token_rows=True, slot_decode=False)
        ),
        _republish_reference=lambda r, c: republished.append(r.reference_point),
    )
    RoundDriver._release(driver, [row])
    assert len(republished) == (0 if finished else 1)
    assert row.adopted_point is None
    if not finished:
        assert republished[0][0] == PREFIX and row.cache is None


def test_an_accepted_lookup_lets_go_of_the_adopted_entry():
    m = _mgr()
    entry = SimpleNamespace(token_ids=(1, 2), prompt_cache=_row_caches())
    m._hit_undo.append({"n": PREFIX, "adopted": ("key", entry)})
    assert m.accept_lookup(PREFIX) == ("key", entry)
    assert "adopted" not in m._hit_undo[-1]  # nothing pins the row's buffers
    assert m.accept_lookup(PREFIX) is None


@pytest.mark.parametrize(
    ("budget", "free", "padded"),
    [
        (1 << 40, 1 << 40, True),
        (1 << 20, 1 << 40, False),  # the padded entry would not stay in the RAM tier
        (1 << 40, 1 << 20, False),  # the host has no room for the pad
    ],
)
def test_the_pad_happens_only_when_the_padded_entry_fits(budget, free, padded):
    store = _Store(memory_max_bytes=budget, _memory_headroom=lambda: free)
    row = SimpleNamespace(apc=store)
    before = engagement.snapshot().get("apc_reference_headroom_unaffordable", {})
    got = _affordable_headroom(
        row, _row_caches(), [], PREFIX, REFERENCE_HEADROOM_TOKENS
    )
    assert got == (REFERENCE_HEADROOM_TOKENS if padded else 0)
    after = engagement.snapshot().get("apc_reference_headroom_unaffordable", {})
    assert (after.get("count", 0) - before.get("count", 0)) == (0 if padded else 1)


def test_a_refused_adoption_is_billed_again():
    m = _mgr()
    entry = SimpleNamespace(token_ids=(1, 2), prompt_cache=_row_caches())
    m.adopted_tokens = PREFIX
    m._hit_undo.append(
        {
            "n": PREFIX,
            "adopted": ("key", entry),
            "deltas": {},
            "ekey": None,
            "eprior": None,
        }
    )
    m.retract_lookup(PREFIX)
    assert m.adopted_tokens == 0 and m._exact_cache["key"] is entry


@pytest.mark.parametrize(
    ("mode", "finished", "faulted", "published"),
    [
        ("end", True, True, True),  # a grammar dead end: the checkpoint is the prompt's
        ("join", True, True, True),  # a dead end on the first token: it never joins
        ("join", True, False, True),  # max_tokens 1: the same way out
        ("end", False, False, False),  # cancelled
    ],
)
def test_a_reference_checkpoint_survives_a_row_that_ends_without_joining(
    mode, finished, faulted, published
):
    caches = _row_caches()
    republished = []
    row = SimpleNamespace(
        apc=None, mtp_cache=None, req=SimpleNamespace(ids=list(range(48))), salt=1
    )
    row.reference_point = (*_capture(row, caches)[:4], mode)
    row.adopted_point, row.finished, row.cache = None, finished, caches
    row.generated, row.slot, row.ngram, row.adapter_bank = 0, None, None, None
    row.faulted = faulted
    driver = SimpleNamespace(
        head=None,
        rows=[],
        batch=None,
        finish_hook=None,
        recovery=SimpleNamespace(drop=lambda handle: [], room=0, saw=lambda exc: None),
        copy_rows=SimpleNamespace(drop=lambda rows: None),
        _lazy_ids={},
        _pending_heads={},
        dflash=None,
        layer=SimpleNamespace(
            caps=SimpleNamespace(per_token_rows=True, slot_decode=False)
        ),
        _republish_reference=lambda r, c: republished.append(c),
    )
    RoundDriver._release(driver, [row])
    assert len(republished) == int(published)
    assert (row.cache is None) == published


def test_a_row_that_leaves_takes_its_id_keyed_entries_with_it():
    row = SimpleNamespace(
        apc=None, mtp_cache=None, req=SimpleNamespace(ids=[1]), salt=1, cache=None
    )
    row.adopted_point = row.reference_point = None
    row.generated, row.slot, row.hslot = 0, None, None
    row.ngram, row.adapter_bank, row.finished, row.faulted = None, None, False, False
    driver = SimpleNamespace(
        head=None,
        rows=[],
        batch=None,
        finish_hook=None,
        recovery=SimpleNamespace(drop=lambda handle: [], room=0, saw=lambda exc: None),
        copy_rows=SimpleNamespace(drop=lambda rows: None),
        dflash=None,
        layer=SimpleNamespace(
            caps=SimpleNamespace(per_token_rows=True, slot_decode=False)
        ),
        _lazy_ids={id(row): True},
        _pending_heads={id(row): object()},
    )
    RoundDriver._release(driver, [row])
    assert not driver._lazy_ids and not driver._pending_heads


def _leaving(**kw):
    row = SimpleNamespace(
        apc=None, mtp_cache=None, req=SimpleNamespace(ids=list(range(48))), salt=1,
        generated=0, slot=None, hslot=None, ngram=None, adapter_bank=None,
        finished=True, faulted=True, cache=_row_caches(), adopted_point=None,
        reference_point=None,
    )  # fmt: skip
    row.__dict__.update(kw)
    return row


def _releasing(republish):
    return SimpleNamespace(
        head=None,
        rows=[],
        batch=None,
        finish_hook=None,
        recovery=SimpleNamespace(drop=lambda handle: [], room=0, saw=lambda exc: None),
        copy_rows=SimpleNamespace(drop=lambda rows: None),
        dflash=None,
        layer=SimpleNamespace(
            caps=SimpleNamespace(per_token_rows=True, slot_decode=False)
        ),
        _lazy_ids={},
        _pending_heads={},
        _republish_reference=republish,
    )


def test_a_reference_checkpoint_that_cannot_be_stored_fails_no_step():
    def out_of_memory(row, caches):
        raise MemoryError("no room")

    row = _leaving(reference_point=(PREFIX, [], [], [], "end"))
    RoundDriver._release(_releasing(out_of_memory), [row])
    assert row.cache is None and row.reference_point is None


@pytest.mark.parametrize("finished", [True, False])
def test_a_longer_checkpoint_goes_back_before_the_adopted_tip(finished):
    stored = []
    row = _leaving(
        finished=finished,
        adopted_point=(PREFIX, [], [], [], "end"),
        reference_point=(PREFIX + 16, [], [], [], "end"),
    )
    RoundDriver._release(
        _releasing(lambda r, c: stored.append(r.reference_point[0])), [row]
    )
    # a finished (faulted) row has the longer prompt's buffers; a cancelled one may not
    assert stored == [PREFIX + 16 if finished else PREFIX]
