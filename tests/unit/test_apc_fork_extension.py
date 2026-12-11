"""C33: storing a longer prompt that extends a stored prompt keeps the shorter prompt's tip restorable.

Served 27B / Flash-Next: prompt A (60K) is stored, then B (A extended to 120K) is stored with its fork points. Resending A then restored
0 tokens on this branch, while main restored A's tip (59904). The test stores the same chains and looks A up exactly.
"""

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.apc_manager_support import _cache, _coordinator, _mgr  # noqa: E402

N_A = 58674
N_B = 2 * N_A


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def lookup(coordinator, ids):
    return coordinator.lookup(
        ids,
        extra_hash=7,
        safe_lookup_min=0,
        suffix_is_text_only=lambda _: True,
        prefix_has_media=lambda _: False,
    )


def store_chain(manager, ids):
    c = _coordinator(manager)
    c.checkpoint_lengths(ids, set())
    for n in sorted(c._store_lengths):
        assert not c.store_declines(n), n
        assert manager.store_exact_cache(ids[:n], _cache(n), extra_hash=7)
    return sorted(c._store_lengths)


def test_resending_the_shorter_prompt_restores_its_tip_after_a_longer_extension_is_stored():
    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    ids_a = list(range(N_A))
    stored_a = store_chain(manager, ids_a)
    tip_a = stored_a[-1]
    manager.begin_request()
    ids_b = ids_a + [10**6 + k for k in range(N_B - N_A)]
    stored_b = store_chain(manager, ids_b)
    manager.begin_request()
    hit = lookup(_coordinator(manager), ids_a)
    restored = None if hit is None else hit["prefix_len"]
    assert restored == tip_a, (
        f"resend of A restored {restored}, expected its tip {tip_a}: stored A {stored_a} stored B {stored_b}"
    )


def test_extension_stored_after_a_restore_of_the_shorter_tip_keeps_that_tip_restorable():
    """Served shape: B restores A's tip (hit 59904) before its own chain is stored, so A's entries become views of B's rows."""
    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    ids_a = list(range(N_A))
    stored_a = store_chain(manager, ids_a)
    tip_a = stored_a[-1]
    ids_b = ids_a + [10**6 + k for k in range(N_B - N_A)]
    manager.begin_request()
    hit_b = lookup(_coordinator(manager), ids_b)
    assert hit_b is not None and hit_b["prefix_len"] == tip_a, (
        "B did not restore A's tip"
    )
    manager.begin_request()
    stored_b = store_chain(manager, ids_b)
    manager.begin_request()
    before = sorted(e.token_ids.__len__() for e in manager._exact_cache.values())
    hit = lookup(_coordinator(manager), ids_a)
    restored = None if hit is None else hit["prefix_len"]
    assert restored == tip_a, (
        f"resend of A restored {restored}, expected its tip {tip_a}: "
        f"stored A {stored_a} stored B {stored_b} entries before resend {before}"
    )
