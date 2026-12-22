"""B-475: three cache functions no test would have caught a one-line defect in (values taken from the keys when rows are
shared; a supersede scan crossing namespaces; a reference checkpoint without its MTP head cells). Keys and values differ,
so swapping them shows."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_vlm.apc import _sequence_hash  # noqa: E402
from mlx_vlm.models.cache import KVCache  # noqa: E402

from tests.support.apc_manager_support import _mgr  # noqa: E402
from yunshu_engine.apc_manager import SpillDiskStore  # noqa: E402
from yunshu_engine.round_driver.driver import RoundDriver  # noqa: E402

BLOCK = 16
TOKENS = tuple(range(1, 201))


def _kv(rows: int, seed: int = 0, logical: int | None = None):
    mx.random.seed(seed)
    full = 256
    k = mx.random.normal((1, 2, full, 8))[..., :rows, :]
    v = mx.random.normal((1, 2, full, 8))[..., :rows, :]
    kv = KVCache()
    kv.keys, kv.values = mx.array(k), mx.array(v)
    kv.offset = rows if logical is None else logical
    mx.eval(kv.keys, kv.values)
    return kv


def test_an_anchor_re_pointed_at_a_longer_checkpoint_keeps_its_own_keys_and_values():
    m = _mgr()
    short, long = TOKENS[:100], TOKENS
    assert m.store_exact_cache(list(short), [_kv(100)])
    assert m.store_exact_cache(list(long), [_kv(200)])
    anchor = _sequence_hash(short, 0, m.block_size)
    m._anchors[anchor] = 1
    m._last_hit = (short, 0)
    before = m._exact_cache[anchor].prompt_cache[0]
    want_k, want_v = mx.array(before.keys), mx.array(before.values)
    shared, views, _freed = m._share_anchor_rows(long, 0)
    after = m._exact_cache[anchor].prompt_cache[0]
    assert views, "nothing was shared: the test proves nothing"
    assert mx.array_equal(after.keys[..., :100, :], want_k).item()
    assert mx.array_equal(after.values[..., :100, :], want_v).item()


def test_the_supersede_scan_stays_in_its_namespace(tmp_path):
    store = SpillDiskStore(tmp_path, namespace="ns", num_workers=1, max_bytes=1 << 30)
    try:
        short, long = TOKENS[:64], TOKENS[:128]
        for extra in (0, 9):
            key = _sequence_hash(short, extra, BLOCK)
            assert store.write_now(key, short, extra, [_kv(64)], True)
        store.flush()
        found = store.exact_prefixes_of(long, 0)
        assert found == [_sequence_hash(short, 0, BLOCK)]
        assert store.exact_prefixes_of(long, 0, exclude=found[0]) == []
        assert store.exact_prefixes_of(TOKENS[:64], 0) == []  # not strictly shorter
    finally:
        store.close()


def test_a_reference_checkpoint_carries_the_mtp_head_cells():
    head = _kv(32, seed=3)
    want = mx.array(head.keys)

    class Apc:
        manager = SimpleNamespace()
        stored = None

        def defer_reference_checkpoint(self, ids, cache, extra_hash=0):
            self.stored = cache
            return True

        def flush_deferred_checkpoints(self):
            pass

    apc = Apc()
    row = SimpleNamespace(
        reference_point=(32, [{}], [head], [], "join"),
        apc=apc,
        mtp_cache=None,
        req=SimpleNamespace(ids=list(range(64))),
        salt=1,
    )
    RoundDriver._republish_reference(SimpleNamespace(), row, [_kv(48, seed=1)])
    assert len(apc.stored) == 2, "the head cell must follow the main cells"
    got = apc.stored[1]
    assert got._yunshu_apc_head and mx.array_equal(got.keys[..., :32, :], want).item()
