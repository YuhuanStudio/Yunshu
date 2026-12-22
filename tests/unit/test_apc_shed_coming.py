"""B-519: evicted bytes the SSD writer still holds are coming, not free: asked for once, and waited for before a refusal."""

import threading
import time
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.apc_manager_support import _cache, _mgr  # noqa: E402
from yunshu_engine import batch_runner  # noqa: E402
from yunshu_engine.apc_manager import SpillDiskStore  # noqa: E402
from yunshu_engine.batch_runner import BatchRunner  # noqa: E402
from yunshu_engine.memory_admission import LEVEL_NORMAL  # noqa: E402

N = 512


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def _bytes() -> int:
    from mlx_vlm.apc import _cache_nbytes

    return _cache_nbytes(_cache(N))


@pytest.fixture
def slow(tmp_path, monkeypatch):
    """A manager with three checkpoints in RAM whose SSD writer does nothing until ``gate`` is set."""
    from mlx_vlm.apc import _sequence_hash

    gate = threading.Event()
    write = SpillDiskStore._write_payload

    def held(self, *args):
        gate.wait(60)
        return write(self, *args)

    monkeypatch.setattr(SpillDiskStore, "_write_payload", held)
    disk = SpillDiskStore(tmp_path, namespace="ns", num_workers=1)
    m = _mgr()
    m.disk = disk
    m._exact_cache.spill = m._spill  # as a manager built over its SSD tier has it
    for c in (1, 2, 3):
        ids = tuple(range(c * 100_000, c * 100_000 + N))
        m._exact_cache[_sequence_hash(ids, 0, m.block_size)] = SimpleNamespace(
            prompt_cache=_cache(N), token_ids=ids, extra_hash=0
        )
    yield m, disk, gate
    gate.set()
    disk.flush()


def _runner(m, gate):
    r = BatchRunner.__new__(BatchRunner)
    r.apc_manager, r.memory_gate, r.feature_store = m, gate, None
    r._last_shed = 0.0
    return r


def test_evicted_bytes_are_coming_until_the_writer_is_done(slow):
    m, disk, gate = slow
    assert m.coming_bytes() == 0
    assert m.shed_ram(1) == _bytes()
    assert m.coming_bytes() == _bytes()
    gate.set()
    disk.flush()
    assert m.coming_bytes() == 0


def test_the_next_tick_does_not_ask_again_for_what_is_coming(slow):
    m, disk, gate = slow
    mem = SimpleNamespace(
        pressure_shortfall=lambda: _bytes(), sheds=0, shed_bytes=0
    )  # the reading has not moved: the writer still holds the last batch
    r = _runner(m, mem)
    for _ in range(3):
        r._last_shed = 0.0
        r._shed_under_pressure()
    assert len(m._exact_cache) == 2 and mem.sheds == 1


class _Gate:
    """Free memory is what was there plus what the writer has let go of."""

    def __init__(self, m):
        self.m, self.read_at, self.total = m, 0.0, None

    def host(self):
        return SimpleNamespace(level=LEVEL_NORMAL)

    def chunk_workspace(self, tokens, n):
        return int(_bytes() / (1 + batch_runner.ESTIMATE_MARGIN))

    def available(self):
        gone = (3 - len(self.m._exact_cache)) * _bytes()
        return gone - self.m.coming_bytes()

    def held_bytes(self):
        return 0

    def forget(self):
        pass


def _chunk(m):
    r = _runner(m, _Gate(m))
    r.yield_background = lambda: False
    r.ledger = SimpleNamespace(RETRY_AFTER_S=1)
    row = SimpleNamespace(done=0, req=SimpleNamespace(ids=[0] * N))
    return r._chunk_refusal(row, N)


def test_a_chunk_waits_for_the_writer_before_it_refuses(slow):
    m, disk, gate = slow
    timer = threading.Timer(0.3, gate.set)
    timer.start()
    try:
        assert _chunk(m) is None
    finally:
        timer.cancel()
    assert len(m._exact_cache) == 2  # one checkpoint was enough


def test_the_wait_is_bounded(slow, monkeypatch):
    m, disk, gate = slow
    monkeypatch.setattr(batch_runner, "CHUNK_WAIT_S", 0.2)
    t0 = time.monotonic()
    assert _chunk(m) is not None
    assert 0.2 <= time.monotonic() - t0 < 5
    assert len(m._exact_cache) == 2
