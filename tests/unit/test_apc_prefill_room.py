"""SPEC-192 row 1 (B-677): what gives way before a prefill starts.

The row's premise ("a prefill frees nothing before it starts; the prefix cache gives way only after an
allocation is refused") is NOT true: ``prepare_prefill`` runs the protective eviction itself, so a
checkpoint the SSD tier can restore gives way at admission, the checkpoint another live row references
and the one this request restores from are spared, and what gives way keeps its registration so the SSD
tier can still restore it.

The order inside that admission is pinned by measurement, not by taste. Returning the allocator's freed
Metal buffers before the free-memory reading does NOT raise the reading: ``_memory_headroom`` reads
``min(working set - active memory, psutil available + mx.get_cache_memory())``, and on this machine
``mx.clear_cache()`` moves 4 GiB out of the cache while psutil's available (``inactive + free``) does
not take them back, so the second reading comes out 4 GiB LOWER and the target drops more checkpoints
than the first one did (gpuq 1229-134844-00-s192r1-metal: cache 4294967296 -> 0, available
51117211648 -> 51117211648). The release stays where it is — after the drops — and these two tests pin
what the admission does and does not give way.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.apc_manager_support import _cache, _mgr  # noqa: E402
from yunshu_engine import apc_manager as mod  # noqa: E402
from yunshu_engine.apc_manager import SpillDiskStore, YunshuAPCManager  # noqa: E402

_BASE = YunshuAPCManager.__bases__[0]
ENTRY = 1 << 30  # what one checkpoint really gives back, far above its own rows


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def _tokens(i: int) -> list[int]:
    return list(range(100 + 700 * i, 612 + 700 * i))


def _anchored_set(tmp_path, n: int):
    """``n`` anchors whose RAM entry sits in the cache and whose copy the SSD tier holds."""
    from mlx_vlm.apc import _sequence_hash

    m = _mgr()
    disk = SpillDiskStore(tmp_path, namespace="ns", num_workers=1)
    keys = []
    for i in range(n):
        toks = _tokens(i)
        cache = _cache(len(toks))
        key = _sequence_hash(tuple(toks), 0, m.block_size)
        assert disk.write_now(key, tuple(toks), 0, cache, True)
        disk.flush()
        m._exact_cache[key] = SimpleNamespace(
            prompt_cache=cache, token_ids=tuple(toks), extra_hash=0
        )
        m._anchors[key] = len(toks)
        m._anchor_sig[key] = (toks[-1], toks[len(toks) // 2])
        keys.append(key)
    m.disk = disk
    m.memory_reserve_bytes = m._prefill_reserve_bytes = 0
    m.memory_max_bytes = 100 * ENTRY
    return m, keys


def _drops(monkeypatch, m, seen: list | None = None):
    """The real protective drop, recorded; the upstream LRU pass is stubbed so it evicts nothing."""
    calls = seen if seen is not None else []
    real = YunshuAPCManager._drop_anchor

    def drop(self, forget=True, require_disk=False):
        out = real(self, forget=forget, require_disk=require_disk)
        calls.append(("anchor", forget, require_disk, out))
        return out

    monkeypatch.setattr(YunshuAPCManager, "_drop_anchor", drop)
    monkeypatch.setattr(
        _BASE,
        "_make_room",
        lambda self, a, *, retain_bytes=0: (calls.append(("lru", a)), True)[1],
    )
    return calls


def test_a_prefill_frees_the_cache_before_it_starts(tmp_path, monkeypatch):
    # B-677's premise, measured: admission evicts by itself, and it evicts in the row's order — a
    # checkpoint another live row references and the one this request restores from are never given
    # way, and what is given way keeps its registration so the SSD tier can still restore it
    m, keys = _anchored_set(tmp_path, 3)
    monkeypatch.setattr(
        YunshuAPCManager,
        "_resident_bytes_locked",
        lambda self: ENTRY * len(self._exact_cache),
    )
    m._head_keys = {keys[2]}  # the checkpoint another live row references
    m._retry_anchor = keys[1]  # the checkpoint this request restores from
    m._memory_headroom = lambda: 0
    calls = _drops(monkeypatch, m)
    monkeypatch.setattr(mod, "release_freed_buffers", lambda n: None)

    assert m.prepare_prefill(ENTRY) is True
    assert list(m._exact_cache) == [keys[1], keys[2]], (
        f"the wrong checkpoint gave way before the prefill: {calls}"
    )
    assert keys[0] in m._anchors, "a dropped checkpoint lost its registration"
    assert calls[0][:3] == ("anchor", False, True), calls[0]
    assert calls[-1][0] == "lru", calls


def test_a_prefill_that_fits_frees_nothing(tmp_path, monkeypatch):
    # "No cost when it fits": nothing is released, nothing is dropped
    m, keys = _anchored_set(tmp_path, 3)
    m._memory_headroom = lambda: 10 * ENTRY
    calls = _drops(monkeypatch, m)
    released: list = []
    monkeypatch.setattr(mod, "release_freed_buffers", lambda n: released.append(n))

    assert m.prepare_prefill(ENTRY) is True
    assert list(m._exact_cache) == list(keys)
    assert [c for c in calls if c[0] == "anchor"] == []
    assert released == []
