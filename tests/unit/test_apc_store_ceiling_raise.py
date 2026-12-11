"""A checkpoint bigger than the RAM ceiling is held in RAM when the SSD tier cannot take it.

The 2026-12-08 production outage mode: the load-time budget saw a healthy SSD volume and sized
the RAM tier as a 1 GiB hot tier; the volume's free space then hovered at the cache reserve, so
every spill was gated ("write skipped, 93.x GiB free would fall under the 93.2 GiB reserve").
The ~4.6 GB conversation checkpoints were refused by BOTH the ceiling and the gate — they existed
nowhere — and every follow-up turn re-prefilled from cold (~55 s at 174K tokens; one lookup read
4.6 GB back off a cold page cache in 71.5 s). The ceiling is load-time policy; the store path now
re-checks the tier's real health and raises the ceiling (bounded at a quarter of the machine, like
the auto budget) so the entry is retained — the same policy as the engine's no-tier branch ("so
long checkpoints are not dropped"). System headroom inside _make_room remains the binding gate:
when memory is truly tight the store still fails, and a healthy tier keeps the hot-tier design
(small RAM tier, checkpoints on SSD).
"""

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_vlm.models.cache import KVCache  # noqa: E402

import yunshu_engine.apc_manager as am  # noqa: E402
from tests.support.apc_write_behind_support import _disk_mgr, _ids  # noqa: E402

GIB = 1 << 30


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def entry(n: int, width: int = 64):
    """One dense KVCache entry of n tokens: keys+values = 512n bytes (float32)."""
    kv = KVCache()
    kv.update_and_fetch(mx.ones((1, 1, n, width)), mx.ones((1, 1, n, width)))
    mx.eval(kv.keys, kv.values)
    return [kv]


class _FakeBudget:
    """Read-only stand-in for the root-wide DiskBudget's query surface."""

    def __init__(self, free_gib: float, reserve_gib: float, paused: bool = False):
        self._free = int(free_gib * GIB)
        self._reserve = int(reserve_gib * GIB)
        self.paused = paused

    def free(self):
        return self._free

    def reserve(self):
        return self._reserve


N = 32768  # 16 MiB entry
CEILING = 8 << 20  # 8 MiB: the entry does not fit


def _mgr(tmp_path, ceiling=CEILING):
    manager = _disk_mgr(tmp_path)
    manager.memory_max_bytes = ceiling
    return manager


def test_tier_unreliable_mirrors_the_load_check_and_the_write_gate(tmp_path):
    manager = _mgr(tmp_path)
    size = 4 * GIB
    # no budget attached: cannot query, keep the historical behaviour
    manager.disk.budget = None
    assert manager._tier_unreliable(size) is False
    # no tier at all: RAM-only mode must hold checkpoints
    manager.disk = None
    assert manager._tier_unreliable(size) is True
    manager = _mgr(tmp_path)
    # paused spilling
    manager.disk.budget = _FakeBudget(120.0, 93.2, paused=True)
    assert manager._tier_unreliable(size) is True
    # room below the load-time _SSD_MIN_ROOM_GIB(8) margin: the tier looks writable per-write
    # but the engine's own health bar says it cannot take a long-session checkpoint
    manager.disk.budget = _FakeBudget(100.0, 93.2)
    assert manager._tier_unreliable(size) is True
    # the write itself would eat into the reserve
    manager.disk.budget = _FakeBudget(94.0, 93.2)
    assert manager._tier_unreliable(size) is True
    # healthy: room above the margin and the write fits above the reserve
    manager.disk.budget = _FakeBudget(120.0, 93.2)
    assert manager._tier_unreliable(size) is False


def test_store_holds_an_over_ceiling_checkpoint_when_the_tier_is_unreliable(
    tmp_path, monkeypatch
):
    manager = _mgr(tmp_path)
    monkeypatch.setattr(manager, "_tier_unreliable", lambda size: True)
    tokens = _ids(1, N)
    assert manager.store_exact_cache(tokens, entry(N), extra_hash=7) is True
    assert manager.memory_max_bytes > CEILING, "the ceiling was not raised"
    assert manager.holds_exact(tokens, 7), "the entry was not held in RAM"
    # and it is restorable from RAM
    cache, n = manager.lookup_exact_cache(
        tokens + _ids(1000, 64),
        extra_hash=7,
        max_prefix_tokens=N,
        min_prefix_tokens=N - 1,
    )
    assert n == N and cache is not None


def test_a_healthy_tier_keeps_the_hot_design(tmp_path, monkeypatch):
    manager = _mgr(tmp_path)
    monkeypatch.setattr(manager, "_tier_unreliable", lambda size: False)
    tokens = _ids(1, N)
    assert manager.store_exact_cache(tokens, entry(N), extra_hash=7) is True
    assert manager.memory_max_bytes == CEILING, (
        "a healthy tier must not raise the ceiling"
    )
    assert not manager.holds_exact(tokens, 7), "the hot tier keeps checkpoints on SSD"
    from tests.support.apc_write_behind_support import _files

    assert _files(tmp_path), "the checkpoint was not spilled to the SSD tier"


def test_truly_tight_memory_still_fails_the_store(tmp_path, monkeypatch):
    manager = _mgr(tmp_path)
    monkeypatch.setattr(manager, "_tier_unreliable", lambda size: True)
    monkeypatch.setattr(manager, "_memory_headroom", lambda: 0)
    # the spill is gated too: nothing can take the checkpoint
    manager.disk._write_payload = lambda *a, **k: False
    tokens = _ids(1, N)
    assert manager.store_exact_cache(tokens, entry(N), extra_hash=7) is False
    assert not manager.holds_exact(tokens, 7)


def test_the_raise_is_capped_at_a_quarter_of_the_machine(tmp_path, monkeypatch):
    manager = _mgr(tmp_path)
    monkeypatch.setattr(am, "total_memory_bytes", lambda: 16 * GIB)
    manager._prefill_reserve_bytes = 8 * GIB
    manager._raise_ram_ceiling(64 * GIB)  # need far past the cap
    assert manager.memory_max_bytes == 4 * GIB, "cap = _MAX_SHARE(0.25) x 16 GiB"
