"""A queued SSD write, a served in-flight write and an adopted entry never share mutable state (R2-MEMORY M1 / M2).

Real ``ArraysCache`` (the recurrent state list the GDN step assigns into), ``KVCache`` (rows written in place into spare
capacity) and Qwen4's ``QSAKVCache``. The writer thread is held on a gate while a row steps on; the file must hold the
state at n tokens.
"""

from __future__ import annotations

import threading

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_vlm.apc import _sequence_hash  # noqa: E402
from mlx_vlm.models.cache import ArraysCache, KVCache  # noqa: E402
from mlx_vlm.models.qwen4_exp.language import QSAKVCache  # noqa: E402

from yunshu_engine.apc_manager import SpillDiskStore, YunshuAPCManager  # noqa: E402

N, CAP, BLOCK = 32, 64, 16
TOKENS = tuple(range(1, N + 1))
PROMPT = tuple(range(1, 41))  # the next turn: TOKENS + 8


def _row():
    """A row's cache at N tokens, K/V with spare capacity: states hold 1.0, K/V rows below N hold 1.0."""
    rec = ArraysCache(2)
    rec.cache = [mx.ones((1, 4, 8)), mx.ones((1, 2, 3))]
    kvs = []
    for cls in (KVCache, QSAKVCache):
        kv = cls()
        kv.keys = mx.concatenate(
            [mx.ones((1, 2, N, 4)), mx.zeros((1, 2, CAP - N, 4))], 2
        )
        kv.values = mx.array(kv.keys)
        kv.offset = N
        kvs.append(kv)
    qsa = kvs[1]
    qsa.index_keys = mx.ones((1, N, 4))
    qsa.index_position_ids = mx.ones((1, N))
    cache = [rec, *kvs]
    mx.eval(
        rec.cache,
        *[a for c in kvs for a in (c.keys, c.values)],
        qsa.index_keys,
        qsa.index_position_ids,
    )
    return cache


def _step_on(cache):
    """What the row does next: the recurrent states are assigned into the list, rows are written in place past N, the
    indexer grows and the offsets advance (lazy: nothing is evaluated)."""
    rec, kv, qsa = cache
    rec[0] = mx.full((1, 4, 8), 5.0) + 0
    rec[1] = mx.full((1, 2, 3), 5.0) + 0
    for c in (kv, qsa):
        for name in ("keys", "values"):
            a = getattr(c, name)
            if a.shape[2] < N + 4:  # no spare capacity: the row regrows its own buffer
                setattr(c, name, mx.concatenate([a, mx.zeros((1, 2, 4, 4))], 2))
            getattr(c, name)[..., N : N + 4, :] = mx.full((1, 2, 4, 4), 9.0)
        c.offset = N + 4
    qsa.index_keys = mx.concatenate([qsa.index_keys, mx.full((1, 4, 4), 9.0)], 1)
    qsa.index_position_ids = mx.concatenate(
        [qsa.index_position_ids, mx.full((1, 4), 9.0)], 1
    )


def _assert_state_at_n(arrays):
    assert arrays
    for name, a in arrays.items():
        a = a.astype(mx.float32)
        assert float(a.max()) <= 1.0, f"{name} holds a later state"
        if a.ndim == 4:
            assert a.shape[2] == N, f"{name} has {a.shape[2]} rows"
        elif a.ndim >= 2 and a.shape[1] in (N, N + 4):
            assert a.shape[1] == N, f"{name} has {a.shape[1]} rows"


@pytest.fixture()
def gate(monkeypatch):
    """The writer thread waits on the gate before it serializes."""
    ev = threading.Event()
    real = SpillDiskStore._write_payload_impl

    def impl(self, shard_id, block_hashes, payload):
        if threading.current_thread().name.startswith("apc-disk-"):
            assert ev.wait(20), "test never opened the writer gate"
        return real(self, shard_id, block_hashes, payload)

    monkeypatch.setattr(SpillDiskStore, "_write_payload_impl", impl)
    return ev


def _manager(tmp_path, **kw):
    disk = SpillDiskStore(tmp_path, namespace="own", num_workers=1, max_bytes=1 << 30)
    disk.queue_max_bytes = 1 << 30
    mgr = YunshuAPCManager(
        num_blocks=64, block_size=BLOCK, disk=disk, overrides={"memory_max_gb": 1}, **kw
    )
    return mgr, disk


def _key(tokens=TOKENS):
    return _sequence_hash(tokens, 0, BLOCK)


def _file(disk, key):
    return mx.load(str(disk._shard_path(disk._exact_id_for(key))))


def test_a_queued_write_stores_the_state_at_n_while_the_row_steps_on(tmp_path, gate):
    _mgr_, disk = _manager(tmp_path)
    try:
        row = _row()
        assert disk.write_now(_key(), TOKENS, 0, row)
        _step_on(row)
        gate.set()
        disk.flush()
        _assert_state_at_n(_file(disk, _key()))
    finally:
        gate.set()
        disk.close()


def test_two_serves_of_one_write_share_nothing_mutable(tmp_path, gate):
    mgr, disk = _manager(tmp_path)
    try:
        assert disk.write_now(_key(), TOKENS, 0, _row())
        hit = disk.serveable_prefix_write(list(PROMPT), 0, 0, len(PROMPT) - 1)
        assert hit is not None and hit[0] == N
        first, _n, _k = mgr._apply_inflight_serve(hit, PROMPT)
        second, _n, _k = mgr._apply_inflight_serve(hit, PROMPT)
        _step_on(first)
        for c in (second, hit[1]):
            assert (
                float(c[0].cache[0].max()) == 1.0 and float(c[0].cache[1].max()) == 1.0
            )
            assert c[2].offset == N and c[2].index_keys.shape[1] == N
            assert (
                float(c[1].keys[..., : c[1].offset, :].astype(mx.float32).max()) == 1.0
            )
        gate.set()
        disk.flush()
        _assert_state_at_n(_file(disk, _key()))
    finally:
        gate.set()
        disk.close()


def test_adoption_while_the_tip_is_queued_does_not_change_the_file(tmp_path, gate):
    mgr, disk = _manager(tmp_path, persist_on_store=True)
    try:
        # the writer is busy with another file, so the tip's write is queued and not started
        assert disk.write_now(_key((7,) * N), (7,) * N, 0, _row())
        assert mgr.store_exact_cache(list(TOKENS), _row(), _owned=True)
        adopted = mgr._try_adopt_exact_entry(PROMPT, (), {}, N)
        assert adopted is not None
        _step_on(adopted[0])
        gate.set()
        disk.flush()
        _assert_state_at_n(_file(disk, _key()))
    finally:
        gate.set()
        disk.close()


def test_adopting_a_tip_that_is_not_queued_yet_does_not_lose_its_write(tmp_path, gate):
    mgr, disk = _manager(tmp_path, persist_on_store=True)
    try:
        assert disk.write_now(_key((7,) * N), (7,) * N, 0, _row())
        disk.queue_max_bytes = 1  # no queue room: the tip stays in the postponed list
        assert mgr.store_exact_cache(list(TOKENS), _row(), _owned=True)
        assert _key() in mgr._unpersisted
        adopted = mgr._try_adopt_exact_entry(PROMPT, (), {}, N)
        assert adopted is not None
        _step_on(adopted[0])
        gate.set()
        disk.flush()
        _assert_state_at_n(_file(disk, _key()))
    finally:
        gate.set()
        disk.close()
