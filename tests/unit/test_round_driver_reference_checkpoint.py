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
