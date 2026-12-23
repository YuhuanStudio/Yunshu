"""B-529: a checkpoint the SSD writer is queuing or writing serves the next lookup, whatever the prompt's length."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_vlm.apc import _sequence_hash  # noqa: E402
from mlx_vlm.models.cache import KVCache  # noqa: E402

from tests.support.apc_manager_support import _cache, _coordinator, _mgr  # noqa: E402
from yunshu_engine.apc_manager import SpillDiskStore  # noqa: E402

N = 512  # far under HANDOFF_WAIT_MIN_TOKENS: production's 8K Omni prompt was too


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def _ids(conversation: int, n: int = N) -> tuple:
    return tuple(range(conversation * 100_000, conversation * 100_000 + n))


def _kv(n: int) -> list:
    cell = KVCache()
    rows = mx.arange(n * 4, dtype=mx.float32).reshape(1, 1, n, 4)
    cell.update_and_fetch(rows, -rows)
    mx.eval(cell.keys, cell.values)
    return [cell]


@pytest.fixture
def slow(tmp_path, monkeypatch):
    gate = threading.Event()
    write = SpillDiskStore._write_payload

    def held(self, *args):
        gate.wait(60)
        return write(self, *args)

    monkeypatch.setattr(SpillDiskStore, "_write_payload", held)
    disk = SpillDiskStore(tmp_path, namespace="ns", num_workers=1)
    m = _mgr()
    m.disk = disk
    yield m, disk
    gate.set()
    disk.flush()


def _evict(m, ids, cache) -> None:
    key = _sequence_hash(ids, 0, m.block_size)
    m._spill(key, SimpleNamespace(prompt_cache=cache, token_ids=ids, extra_hash=0))


@pytest.mark.parametrize("cache", [_kv, _cache], ids=["kv", "hybrid"])
@pytest.mark.parametrize("ahead", [0, 1], ids=["being-written", "queued"])
def test_an_evicted_checkpoint_serves_while_the_writer_has_it(slow, cache, ahead):
    m, disk = slow
    for i in range(ahead):
        _evict(m, _ids(9 + i), cache(N))
    ids = _ids(1)
    _evict(m, ids, cache(N))
    deadline = time.monotonic() + 5
    while disk.queued_write_count() > ahead and time.monotonic() < deadline:
        time.sleep(0.01)  # the writer picks the first one up
    assert disk.queued_write_count() == ahead  # none waits when it is the one in hand
    got, n = m.lookup_exact_cache([*ids, 5, 6, 7], extra_hash=0)
    assert n == N and got is not None
    want = cache(N)
    assert mx.array_equal(got[-1].keys[..., :N, :], want[-1].keys[..., :N, :])
    got[-1].update_and_fetch(mx.zeros((1, 1, 1, 4)), mx.zeros((1, 1, 1, 4)))
    assert m.stats.exact_hits == 1


def test_a_shorter_write_does_not_replace_a_longer_checkpoint_in_ram(slow):
    m, disk = slow
    ids = _ids(1, N + 64)
    _evict(m, ids[:N], _kv(N))
    m.store_exact_cache(list(ids), _kv(N + 64), extra_hash=0)
    _got, n = m.lookup_exact_cache([*ids, 5], extra_hash=0)
    assert n == N + 64


def test_the_coordinator_s_canonical_lookup_is_served_too(slow):
    m, disk = slow
    c = _coordinator(m)
    first = list(_ids(2, 300))
    second = first + list(range(500, 700))
    policy = {
        "points": [(256, 300)],
        "writes": [(256, 300)],
        "lookup_points": [256],
        "tail": 256,
        "written": 0,
    }
    c.set_request(second, policy)
    ids = tuple(first[:256])
    # what a real store records: the spans the checkpoint was prefilled in
    m._span_plans[_sequence_hash(ids, 0, m.block_size)] = ()
    _evict(m, ids, _kv(256))
    got = c.lookup(
        second,
        extra_hash=0,
        safe_lookup_min=0,
        suffix_is_text_only=lambda _: True,
        prefix_has_media=lambda _: False,
    )
    assert got is not None and got["prefix_len"] == 256


@pytest.mark.parametrize("how", ["clear", "clear_tier"])
def test_a_cleared_cache_does_not_take_back_an_adopted_entry(slow, how):
    # B-058: the undo record of an adoption outlived the clear, and a refusal put the entry back
    m, _disk = slow
    m._hit_undo.append(
        {
            "n": N,
            "deltas": {},
            "ekey": None,
            "eprior": None,
            "adopted": ("key", SimpleNamespace(token_ids=_ids(1), extra_hash=0)),
        }
    )
    if how == "clear":
        m.clear()
    else:
        m.clear_tier("ram")
    m.retract_lookup(N)
    assert not m._exact_cache and not m._hit_undo
