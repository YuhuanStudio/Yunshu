"""A reply cache of an older turn never hides a longer checkpoint of the same conversation (B-536): after a turn
cancelled in its reply, the later replies were not stored and every follow-up restored the pre-cancel tail."""

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.apc_manager_support import _cache, _coordinator, _mgr  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def _kv(n):
    from mlx_vlm.models.cache import KVCache

    kv = KVCache()
    kv.update_and_fetch(mx.ones((1, 1, n, 4)), mx.ones((1, 1, n, 4)))
    mx.eval(kv.keys, kv.values)
    return [kv]


def _lookup(coordinator, ids):
    return coordinator.lookup(
        ids,
        extra_hash=7,
        safe_lookup_min=0,
        suffix_is_text_only=lambda _: True,
        prefix_has_media=lambda _: False,
    )


@pytest.mark.parametrize("make", [_kv, _cache], ids=["plain", "hybrid"])
def test_three_turns_after_a_cancel_move_the_cache_point_on(make):
    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    coordinator = _coordinator(manager)
    turn = list(range(1270))
    assert coordinator.store_decode_tail(turn, make(len(turn)), extra_hash=7)
    # the turn cancelled in its reply stored no reply cache; the next prompt carries the partial reply
    conversation = turn + [5000 + i for i in range(360)]
    for _ in range(3):  # each turn leaves a 64-aligned checkpoint and no reply cache
        boundary = len(conversation) // 64 * 64
        manager.store_exact_cache(conversation[:boundary], make(boundary), extra_hash=7)
        conversation += [6000 + len(conversation) + i for i in range(96)]
        hit = _lookup(coordinator, conversation)
        assert hit is not None and hit["prefix_len"] == boundary
        assert [c.offset for c in hit["warm_cache"] if hasattr(c, "offset")] == [
            boundary
        ]
    # a follow-up of the old turn that leaves the longer checkpoint still resumes the reply cache
    branch = turn + [9000 + i for i in range(40)]
    assert _lookup(coordinator, branch)["prefix_len"] == 1270
