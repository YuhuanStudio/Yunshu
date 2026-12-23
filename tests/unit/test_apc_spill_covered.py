"""B-509: the eviction drops a checkpoint the writer has no room for only when a longer one covers it."""

import threading

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_vlm.apc import APCManager  # noqa: E402

from tests.support.apc_manager_support import _cache, _mgr  # noqa: E402
from yunshu_engine.apc_manager import SpillDiskStore  # noqa: E402

N = 512


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def _ids(conversation: int, n: int) -> tuple:
    return tuple(range(conversation * 100_000, conversation * 100_000 + n))


@pytest.fixture
def slow(tmp_path, monkeypatch):
    """A manager whose SSD writer does not get to work until ``gate`` is set, and whose tier holds one checkpoint."""
    gate = threading.Event()
    write = SpillDiskStore._write_payload

    def held(self, *args):
        gate.wait(60)
        return write(self, *args)

    monkeypatch.setattr(SpillDiskStore, "_write_payload", held)
    disk = SpillDiskStore(tmp_path, namespace="ns", num_workers=1)
    disk.queue_max_bytes = 0  # every eviction is a handoff or nothing
    m = _mgr()
    m.disk = disk
    yield m, disk, gate
    gate.set()
    disk.flush()


def _bytes(n: int) -> int:
    from mlx_vlm.apc import _cache_nbytes

    return _cache_nbytes(_cache(n))


def _put(m, ids) -> int:
    from mlx_vlm.apc import _sequence_hash

    key = _sequence_hash(ids, 0, m.block_size)
    m._exact_cache[key] = _entry(ids)
    return key


def _entry(ids):
    from types import SimpleNamespace

    return SimpleNamespace(prompt_cache=_cache(len(ids)), token_ids=ids, extra_hash=0)


def _evict(m, key) -> None:
    m._spill(key, m._exact_cache.pop(key))


def test_conversations_in_turn_keep_their_only_checkpoints(slow, monkeypatch):
    m, disk, gate = slow
    monkeypatch.setattr(APCManager, "_memory_headroom", lambda self: 1 << 30)
    m.memory_max_bytes = _bytes(N)  # half a tier holds less than one checkpoint
    keys = [_put(m, _ids(c, N)) for c in (1, 2)]
    for key in keys:
        _evict(m, key)
    assert m.dropped_lost == 0 and m.dropped_unpersisted == 0
    held = disk.handoff_outstanding_bytes()
    assert held == 2 * _bytes(N)
    # the writer's arrays are active memory, which the reading already has: not taken off a second time
    assert m._memory_headroom() == 1 << 30
    gate.set()
    disk.flush()
    for key in keys:
        assert disk.load_exact_cache(key) is not None


def test_one_growing_conversation_drops_its_old_prefixes(slow):
    m, disk, gate = slow
    m.memory_max_bytes = _bytes(N)
    keys = [_put(m, _ids(1, N + 64 * i)) for i in range(8)]
    for key in keys[:-1]:
        _evict(m, key)  # the longest stays in RAM
    assert m.dropped_lost == 0
    assert m.dropped_covered == m.dropped_unpersisted >= 5
    gate.set()
    disk.flush()
    # a hybrid cache cannot be cut back: the longest prefix is kept for an edited or regenerated turn
    assert disk.load_exact_cache(keys[-2]) is not None


def test_a_cache_that_can_be_cut_back_is_covered_by_any_longer_one(slow):
    from mlx_vlm.models.cache import KVCache

    def kv(n):
        c = KVCache()
        rows = mx.zeros((1, 1, n, 4))
        c.update_and_fetch(rows, rows)
        return [c]

    m, disk, gate = slow
    m.memory_max_bytes = 0
    first = _put(m, _ids(2, N))
    _evict(m, first)  # the writer is busy
    short, long = _put(m, _ids(1, N)), _put(m, _ids(1, N + 64))
    m._exact_cache[short].prompt_cache = kv(N)
    _evict(m, short)
    assert m.dropped_covered == 1 and long in m._exact_cache


@pytest.mark.parametrize("protected", ["_head_keys", "_retention", "_anchors"])
def test_a_shared_head_or_branch_point_is_never_covered(slow, protected):
    m, disk, gate = slow
    m.memory_max_bytes = 0
    m.memory_reserve_bytes = 0
    _evict(m, _put(m, _ids(2, N)))  # the writer is busy with another conversation
    head, _middle = _put(m, _ids(1, N)), _put(m, _ids(1, N + 64))
    _put(m, _ids(1, N + 128))  # covers both
    with m._plock:
        store = getattr(m, protected)
        if isinstance(store, set):
            store.add(head)
        else:
            store[head] = N
    _evict(m, head)
    assert m.dropped_covered == 0 and m.dropped_lost == 0
    gate.set()
    disk.flush()
    assert disk.load_exact_cache(head) is not None


@pytest.mark.parametrize("queued_first", [False, True])
def test_a_prompt_checkpoint_outlives_its_reply_tail(slow, queued_first):
    # regenerate, or a client that does not send the reasoning back: the tail cannot serve it
    m, disk, gate = slow
    m.memory_max_bytes = 0 if queued_first else _bytes(N)
    other = _put(m, _ids(2, N))
    _evict(m, other)  # the writer is busy with another conversation
    prompt = _put(m, _ids(1, N))
    _put(m, _ids(1, N + 64))  # its reply tail
    _evict(m, prompt)
    if queued_first:  # a later overflow takes nothing back out of the queue
        third = _put(m, _ids(3, N))
        _evict(m, third)
    assert m.dropped_covered == 0
    gate.set()
    disk.flush()
    assert disk.load_exact_cache(prompt) is not None


def test_no_wider_bound_when_the_machine_is_short(slow, monkeypatch):
    m, disk, gate = slow
    m.memory_max_bytes = 0
    m.memory_reserve_bytes = 1 << 30
    monkeypatch.setattr(APCManager, "_memory_headroom", lambda self: 1 << 20)
    for c in (1, 2):
        _evict(m, _put(m, _ids(c, N)))
    assert m.dropped_lost == 1
    assert disk.handoff_outstanding_bytes() == _bytes(N)


def test_a_real_loss_is_counted_and_warned(slow, caplog):
    m, disk, gate = slow
    m.memory_max_bytes = 0
    m.memory_reserve_bytes = 0
    keys = [_put(m, _ids(c, N)) for c in (1, 2, 3)]
    for key in keys:
        _evict(m, key)
    assert m.dropped_lost == 1 and m.dropped_covered == 0
    assert "is lost" in caplog.text
    assert m.snapshot()["dropped_unpersisted_lost"] == 1


def test_a_handoff_is_counted_once_when_admission_asks_about_the_writer(
    slow, monkeypatch
):
    # H58: the queue's bytes already hold it; counted twice, the MLX thread joined the writer for nothing
    m, disk, gate = slow
    m.memory_max_bytes = _bytes(N)
    _evict(m, _put(m, _ids(1, N)))
    held = int(disk.pending_bytes) or _bytes(N)
    assert disk.handoff_outstanding_bytes() == held
    asked = []
    monkeypatch.setattr(
        APCManager, "prepare_prefill", lambda self, n: asked.append(n) is not None
    )
    monkeypatch.setattr(APCManager, "_memory_headroom", lambda self: held)
    m.memory_reserve_bytes = (
        2 * held + held // 2
    )  # more than the headroom and the writer's bytes
    assert m.prepare_prefill(0) is False
    assert len(asked) == 1  # no second, joining, attempt


@pytest.mark.parametrize("how", ["shed_ram", "make_room"])
def test_a_tier_emptied_at_once_hands_the_newest_checkpoint_over_first(
    slow, monkeypatch, how
):
    m, disk, gate = slow
    m.memory_max_bytes = 0
    m.memory_reserve_bytes = 0
    _evict(m, _put(m, _ids(9, N)))  # the writer is busy: room for one more
    older, newest = _put(m, _ids(1, N)), _put(m, _ids(2, N))
    m._exact_cache.spill = m._spill  # as a manager built over its SSD tier has it
    if how == "shed_ram":
        m.shed_ram(1 << 40)
    else:
        monkeypatch.setattr(APCManager, "_memory_headroom", lambda self: 1 << 30)
        m._make_room()
    assert not m._exact_cache and m.dropped_lost == 1
    gate.set()
    disk.flush()
    assert disk.load_exact_cache(newest) is not None
    assert disk.load_exact_cache(older) is None
