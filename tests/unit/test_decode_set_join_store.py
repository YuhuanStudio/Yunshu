"""The slot-join loop (attention layer -> slots -> free the row's cache) lives once, in ``DecodeSet``."""

import inspect
from types import SimpleNamespace

from yunshu_engine.arch.qwen35.decode_batch import DecodeBatch
from yunshu_engine.round_driver.decode_set import DecodeSet
from yunshu_engine.round_driver.dense import DenseBatch


class _Slots:
    def __init__(self):
        self.calls = []

    def write_prefix(self, i, slot, k, v, n):
        self.calls.append(("prefix", i, slot, k, v, n))

    def write_codes(self, i, slot, c, n):
        self.calls.append(("codes", i, slot, c.k_scales, n))

    def settle_layer(self, i):
        self.calls.append(("settle", i))


def test_store_layer_writes_each_row_settles_then_frees_the_layers_row_cache():
    s = DecodeSet()
    s.slots = _Slots()
    plain = SimpleNamespace(cache=[SimpleNamespace(keys="K", values="V")], slot=3, n=7)
    int8 = SimpleNamespace(
        cache=[SimpleNamespace(k_scales="S", keys=None, values=None)], slot=4, n=9
    )
    s._store_layer(0, [plain, int8])
    assert s.slots.calls == [
        ("prefix", 0, 3, "K", "V", 7),
        ("codes", 0, 4, "S", 9),
        ("settle", 0),
    ]
    assert plain.cache == [None] and int8.cache == [None]


def test_both_slot_sets_join_through_the_shared_helpers():
    for cls in (DecodeBatch, DenseBatch):
        src = inspect.getsource(cls.join)
        assert "_alloc_slots" in src and "_store_layer" in src
        assert "write_prefix" not in src and "settle_layer" not in src
