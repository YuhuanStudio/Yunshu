"""Making room evicts anchors protectively first (SPEC-46 L090, upstream kapitsa d36d71f8): the
anchor pass drops RAM entries only (``forget=False``) and only for anchors the SSD tier holds a
copy of (``require_disk=True``) — a budget-evicted branch point stays restorable instead of being
forgotten everywhere. Anchors without a disk copy fall through to the upstream LRU pass, so
eviction never stalls into a refusal. On main the anchor pass forgets every anchor it drops.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.apc_manager_support import _cache, _mgr  # noqa: E402
from yunshu_engine.apc_manager import SpillDiskStore, YunshuAPCManager  # noqa: E402

_BASE = YunshuAPCManager.__bases__[0]


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


TOKENS = list(range(100, 612))


def _anchored(tmp_path, *, with_disk: bool):
    """A manager whose one anchor sits in RAM; with_disk also writes its copy to the SSD tier."""
    from mlx_vlm.apc import _sequence_hash

    m = _mgr()
    cache = _cache(len(TOKENS))
    key = _sequence_hash(tuple(TOKENS), 0, m.block_size)
    if with_disk:
        disk = SpillDiskStore(tmp_path, namespace="ns", num_workers=1)
        assert disk.write_now(key, tuple(TOKENS), 0, cache, True)
        disk.flush()
        m.disk = disk
    m._exact_cache[key] = SimpleNamespace(
        prompt_cache=cache, token_ids=tuple(TOKENS), extra_hash=0
    )
    m._anchors[key] = len(TOKENS)
    m._anchor_sig[key] = (TOKENS[-1], TOKENS[len(TOKENS) // 2])
    m.memory_reserve_bytes = 0
    m._prefill_reserve_bytes = 0
    m._memory_headroom = lambda: 0
    return m, key


def test_make_room_drops_anchors_protectively_before_the_lru_pass(
    tmp_path, monkeypatch
):
    # order 1: the anchor pass asks for the PROTECTIVE drop (forget=False, require_disk=True),
    # and the LRU pass still runs after it
    m, _key = _anchored(tmp_path, with_disk=True)
    calls: list = []
    state = {"n": 0}

    def fake_drop(self, forget=True, require_disk=False):
        calls.append((forget, require_disk))
        state["n"] += 1
        return state["n"] <= 1  # one protective drop, then no more candidates

    monkeypatch.setattr(YunshuAPCManager, "_drop_anchor", fake_drop)
    monkeypatch.setattr(
        _BASE,
        "_make_room",
        lambda self, a, *, retain_bytes=0: (calls.append(("lru", a)), True)[1],
    )
    assert m._make_room(1 << 30) is True
    assert calls[0] == (False, True)
    lru_idx = next(i for i, c in enumerate(calls) if c[0] == "lru")
    # every anchor-pass drop before the LRU pass was the protective one
    assert all(c == (False, True) for c in calls[:lru_idx])
    assert calls[lru_idx] == ("lru", 1 << 30)


def test_the_lru_pass_runs_when_no_anchor_is_droppable(tmp_path, monkeypatch):
    # order 2: an anchor without a disk copy is not dropped protectively — the LRU pass below
    # still gets the ask, so eviction never stalls into a refusal
    m, _key = _anchored(tmp_path, with_disk=False)
    seen: list = []
    monkeypatch.setattr(
        _BASE,
        "_make_room",
        lambda self, a, *, retain_bytes=0: (seen.append(a), True)[1],
    )
    assert m._make_room(1 << 30) is True
    assert seen == [1 << 30]


def test_the_protective_drop_keeps_the_registration_and_the_ssd_copy(tmp_path):
    m, key = _anchored(tmp_path, with_disk=True)
    assert m._drop_anchor(forget=False, require_disk=True) is True
    assert key not in m._exact_cache  # the RAM entry is gone
    assert (
        key in m._anchors and key in m._anchor_sig
    )  # the registration is kept — SSD-restorable


def test_an_anchor_without_a_disk_copy_is_not_dropped_protectively(tmp_path):
    m, key = _anchored(tmp_path, with_disk=False)
    assert m._drop_anchor(forget=False, require_disk=True) is False
    assert key in m._exact_cache  # nothing is lost everywhere
