"""A reference checkpoint (the row's own prefill buffers move into the prefix cache at the join, nothing is copied) serves the same tokens as a copied one,
and a repeated prompt that hits it equals the cold run bit for bit (27B layout on a tiny Qwen3.5 with an MTP head)."""

import pytest

from tests.support.driver_layers import layer_for
from tests.support.round_driver_support import _tiny

mx = pytest.importorskip("mlx.core")

DOC = [(7 * i + 11) % 500 for i in range(600)]
N = 24


@pytest.fixture(scope="module")
def tiny():
    from yunshu_engine.kernels.ragged_attention import tile_ready

    if not mx.metal.is_available() or not tile_ready():
        pytest.skip("needs M5-class tensor ops")
    return _tiny()


def _manager():
    from yunshu_engine.apc_manager import YunshuAPCManager

    mgr = YunshuAPCManager(
        num_blocks=64,
        block_size=16,
        overrides={
            "memory_max_gb": 1,
            "checkpoint_entries": 8,
            "checkpoint_interval_tokens": 256,
        },
        prefill_stride=2048,
        prefill_alignment=64,
    )
    mgr._memory_headroom = lambda: (
        64 << 30
    )  # the test is about buffer ownership, not the host's free memory
    return mgr


def _run(lm, drafter, min_gb):
    from yunshu_engine import engagement, settings
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    settings.set_override("YUNSHU_APC_REFERENCE_MIN_GB", min_gb)
    try:
        mgr = _manager()
        d = RoundDriver(
            lm,
            layer=layer_for(lm),
            drafter=drafter,
            stop_tokens=set(),
            chunk=128,
            apc=mgr,
        )
        before = (
            engagement.snapshot().get("apc_reference_checkpoint", {}).get("count", 0)
        )
        outs, hits = [], []
        for turn in range(2):
            hits.append(d.add(Request(DOC, N, handle=turn)))
            out = []
            while d.busy():
                out += [e.token for e in d.step()]
            outs.append(out)
        after = (
            engagement.snapshot().get("apc_reference_checkpoint", {}).get("count", 0)
        )
        return outs, hits, mgr, after - before
    finally:
        settings.clear_overrides()


@pytest.mark.parametrize("draft", [True, False])
def test_a_reference_checkpoint_serves_the_same_tokens_as_a_copied_one(tiny, draft):
    lm, drafter = tiny
    drafter = drafter if draft else None
    copied, hit_copied, _, count_copied = _run(lm, drafter, 0.0)
    referenced, hit_referenced, _, count_referenced = _run(lm, drafter, 1e-9)
    assert (
        count_copied == 0 and count_referenced >= 1
    )  # the reference path ran, and only when asked
    assert (
        hit_copied[1] > 0 and hit_referenced[1] == hit_copied[1]
    )  # the same checkpoint serves the second prompt
    assert (
        referenced[0] == copied[0]
    )  # a reference checkpoint changes nothing about the cold run
    assert referenced[1] == referenced[0]  # APC hit == cold, bit for bit
    assert copied[1] == copied[0]


def test_the_reference_checkpoint_holds_the_rows_own_buffer_unzeroed(tiny):
    """SPEC-64 (89fe7d00a): a reference checkpoint holds the row's OWN prefill buffer at the join
    (nothing is copied), and the tail past the checkpoint is NO LONGER zeroed. The zeroing
    materialised the whole K/V buffer at every release (the SPEC-58b class stall) and nothing reads
    the tail -- every serialize path slices keys[..., :offset, :]. This pins the integration-level
    ownership: offset is the checkpoint's and the buffer is the row's own capacity, not a copy cut
    to the prefix. The tail's contents are not promised (and never read): tokens-identical is
    pinned by test_a_reference_checkpoint_serves_the_same_tokens_as_a_copied_one, and
    byte-identical serialization with and without the zeroing by test_round_driver_republish."""
    from mlx_vlm.models.cache import KVCache

    from yunshu_engine.apc_manager import _sequence_hash

    lm, drafter = tiny
    _, hits, mgr, _ = _run(lm, drafter, 1e-9)
    prefix = hits[1]
    salts = {e.extra_hash for e in mgr._exact_cache.values()}
    assert len(salts) == 1
    salt = salts.pop()
    entry = mgr._exact_cache[_sequence_hash(tuple(DOC[:prefix]), salt, mgr.block_size)]
    kv = [c for c in entry.prompt_cache if type(c) is KVCache]
    assert kv
    for c in kv:
        assert c.offset == prefix
        # the row's own buffer (its capacity), not a copy cut to the prefix
        assert c.keys.shape[-2] >= prefix
        assert c.values.shape[-2] >= prefix


# ── OPTION A (SPEC-67, lead 21:1x + 02:45): the published end-mode reference carries the
# next-turn headroom the adoption guard needs ─────────────────────────────────────────────────
#
# replay-b3's 13/13 billing-probe verdicts read "capacity < prompt" (KVCache.trim lowers the
# capacity to the logical length at every commit), so the guard declined every adoption (0/0).
# The end-mode publish pads the K/V to logical + REFERENCE_HEADROOM_TOKENS; join mode publishes
# at the join (the first-token critical path) and keeps its shape. These drive the real
# _republish_reference with recording fakes — no Metal, no driver run.


class _RecordingAPC:
    def __init__(self):
        from types import SimpleNamespace

        self.manager = SimpleNamespace()  # no holds_exact: the check is skipped
        self.stored = None
        self.flushed = 0

    def defer_reference_checkpoint(self, ids, cache, extra_hash=0):
        self.stored = (tuple(ids), cache, extra_hash)
        return True

    def flush_deferred_checkpoints(self):
        self.flushed += 1


def _row(apc, mode, prefix=6, ids=None):
    from types import SimpleNamespace

    return SimpleNamespace(
        reference_point=(prefix, [{}], [], [], mode),
        apc=apc,
        req=SimpleNamespace(ids=ids if ids is not None else list(range(20))),
        salt=11,
    )


def _kv_cell(logical):
    from mlx_vlm.models.cache import KVCache

    cell = KVCache()
    cell.keys = mx.ones((1, 1, logical, 4))
    cell.values = mx.ones((1, 1, logical, 4)) * 2
    cell.offset = logical
    return cell


def test_the_end_mode_publish_pads_to_the_next_turn_headroom(caplog):
    import logging

    from yunshu_engine.round_driver.driver import (
        REFERENCE_HEADROOM_TOKENS,
        RoundDriver,
    )

    caplog.set_level(logging.INFO, logger="yunshu_engine.round_driver.driver")
    apc = _RecordingAPC()
    row = _row(apc, "end", prefix=6)
    caches = [_kv_cell(10)]
    RoundDriver._republish_reference(None, row, caches)
    _ids, cache, _salt = apc.stored
    assert apc.flushed == 1
    assert cache[0].offset == 6  # the checkpoint boundary, as before
    # the guard reads keys.shape[2]: the checkpoint's length + the headroom covers the next prompt
    assert cache[0].keys.shape[-2] == 6 + REFERENCE_HEADROOM_TOKENS
    assert cache[0].values.shape[-2] == 6 + REFERENCE_HEADROOM_TOKENS
    # the pad tail is zeros and the logical rows are intact
    assert float(cache[0].keys[0, 0, 9, 0]) == 1.0
    assert float(cache[0].keys[0, 0, 10, 0]) == 0.0
    assert f"{REFERENCE_HEADROOM_TOKENS} tokens of next-turn headroom" in caplog.text


def test_the_join_mode_publish_carries_next_turn_room():
    """The deferred join runs after first-token delivery and can pad the freed prefill buffers."""
    from yunshu_engine.round_driver.driver import (
        REFERENCE_HEADROOM_TOKENS,
        RoundDriver,
    )

    apc = _RecordingAPC()
    row = _row(apc, "join", prefix=6)
    caches = [_kv_cell(10)]
    RoundDriver._republish_reference(None, row, caches)
    _ids, cache, _salt = apc.stored
    assert cache[0].keys.shape[-2] == 6 + REFERENCE_HEADROOM_TOKENS
    assert cache[0].values.shape[-2] == cache[0].keys.shape[-2]


def test_int8_cells_publish_without_headroom():
    """int8 KV (codes + scales): the pad is skipped (today's shape, the guard declines it) —
    padding the scales would need the group layout."""
    from yunshu_engine.kernels.int8_kv import Int8KVCache
    from yunshu_engine.round_driver.driver import RoundDriver

    apc = _RecordingAPC()
    row = _row(apc, "end", prefix=6)
    cell = Int8KVCache()
    cell.keys = mx.zeros((1, 1, 10, 4), mx.int8)
    cell.values = mx.zeros((1, 1, 10, 4), mx.int8)
    cell.k_scales = mx.ones((1, 1, 2, 4))
    cell.v_scales = mx.ones((1, 1, 2, 4))
    cell.offset = 10
    RoundDriver._republish_reference(None, row, [cell])
    _ids, cache, _salt = apc.stored
    assert cache[0].keys.shape[-2] == 10  # unpadded


def test_padded_rows_pads_the_token_axis():
    from yunshu_engine.round_driver.driver import _padded_rows

    a = mx.ones((1, 2, 5, 4))
    p = _padded_rows(a, 3)
    assert tuple(p.shape) == (1, 2, 8, 4)
    assert float(p[0, 0, 0, 0]) == 1.0 and float(p[0, 0, 7, 0]) == 0.0
    b = mx.ones((2, 6, 4))
    assert tuple(_padded_rows(b, 2).shape) == (2, 8, 4)


def test_end_reference_head_is_padded_and_adoptable():
    """A republished MTP head has room for the next turn in both guards."""
    from types import SimpleNamespace

    from tests.support.apc_manager_support import _mgr
    from yunshu_engine.round_driver.driver import RoundDriver

    apc = _RecordingAPC()
    row = _row(apc, "end", prefix=6)
    row.reference_point = (6, [{}], [_kv_cell(6)], [], "end")
    RoundDriver._republish_reference(None, row, [_kv_cell(10)])
    _, cache, _ = apc.stored
    assert cache[0].keys.shape[-2] >= 20
    assert cache[1].keys.shape[-2] >= 20
    assert cache[1].values.shape[-2] == cache[1].keys.shape[-2]
    mgr = _mgr()
    key = 424242
    mgr._exact_cache[key] = SimpleNamespace(
        token_ids=tuple(range(6)), extra_hash=11, prompt_cache=cache
    )
    mgr._note_fresh_tip(key)
    assert mgr.adoptable_protected_prefix(list(range(20)))[0] == 6
    assert (
        mgr._try_adopt_exact_entry(list(range(20)), (), {"extra_hash": 11}, 6)
        is not None
    )


def test_a_tip_that_already_carries_headroom_is_not_padded_again():
    """A cancelled turn puts back an adopted buffer that already has its headroom; padding the capacity stacked 32768 rows
    per cancel (SPEC-67 review F3)."""
    from yunshu_engine.round_driver.driver import (
        REFERENCE_HEADROOM_TOKENS,
        RoundDriver,
    )

    cell = _kv_cell(10)
    for _ in range(3):
        apc = _RecordingAPC()
        RoundDriver._republish_reference(None, _row(apc, "end", prefix=6), [cell])
        cell = apc.stored[1][0]
    assert cell.keys.shape[-2] == 6 + REFERENCE_HEADROOM_TOKENS
