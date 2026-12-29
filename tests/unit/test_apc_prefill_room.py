"""SPEC-192 row 1 (B-677): what gives way before a prefill starts, and in which order.

The row's premise ("a prefill frees nothing before it starts; the prefix cache gives way only after
an allocation is refused") is NOT true on main: ``prepare_prefill`` runs the protective eviction
itself, so a checkpoint the SSD tier can restore gives way at admission and the checkpoint another
live row references is spared. What IS missing is the order inside that admission: the Metal buffers
a finished step already released are returned only AFTER checkpoints have been dropped, so the free
memory reading that sets the eviction target still counts them and more checkpoints give way than the
machine needs. The first test below records the premise, the last two the order.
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


def _pinned(monkeypatch, n: int, headroom: int):
    """``n`` checkpoints of ``ENTRY`` bytes each; ``headroom`` free bytes on every reading."""
    m = _mgr()
    for i in range(n):
        m._exact_cache[i] = SimpleNamespace(
            prompt_cache=_cache(64), token_ids=tuple(_tokens(0)[:64]), extra_hash=0
        )
    monkeypatch.setattr(
        YunshuAPCManager,
        "_resident_bytes_locked",
        lambda self: ENTRY * len(self._exact_cache),
    )
    m.memory_max_bytes = 100 * ENTRY
    m.memory_reserve_bytes = m._prefill_reserve_bytes = 0
    m._memory_headroom = lambda: headroom
    return m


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


def test_metal_buffers_are_freed_before_the_reading_that_sets_the_target(monkeypatch):
    # order 1: the buffers a finished step already released go back BEFORE the free memory reading, so
    # the target is not set against a short reading that counts memory the cache no longer holds
    m = _pinned(monkeypatch, 3, 0)
    m._anchors = dict.fromkeys(range(3), 64)
    seen: list = []
    released: list = []

    def headroom():
        seen.append("read")
        return ENTRY * (3 - len(m._exact_cache))

    def drop(self, forget=True, require_disk=False):
        if not self._exact_cache:
            return False
        seen.append("anchor")
        self._exact_cache.popitem(last=False)
        return True

    m._memory_headroom = headroom
    monkeypatch.setattr(YunshuAPCManager, "_drop_anchor", drop)
    monkeypatch.setattr(
        _BASE,
        "_make_room",
        lambda self, a, *, retain_bytes=0: (seen.append("lru"), True)[1],
    )
    monkeypatch.setattr(
        mod,
        "release_freed_buffers",
        lambda n: (seen.append("release"), released.append(n))[1],
    )

    assert m.prepare_prefill(ENTRY) is True
    assert "release" in seen, f"no Metal buffer was freed: {seen}"
    assert released[0] >= mod.RELEASE_FREED_BYTES
    assert seen.index("release") < seen.index("anchor"), seen
    assert seen[0] == "read", (
        seen
    )  # the first reading is the one that found the shortfall
