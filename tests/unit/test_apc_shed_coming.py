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
from yunshu_engine.round_driver.contracts import CHUNK_WAIT  # noqa: E402
from yunshu_engine.runner_build import reclaim_apc  # noqa: E402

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


def _chunk(m, row=None, runner=None):
    r = runner or _runner(m, _Gate(m))
    r.yield_background = lambda: False
    r.ledger = SimpleNamespace(RETRY_AFTER_S=1, other_models=lambda asking: (0, 0, ""))
    row = row or SimpleNamespace(
        done=0, req=SimpleNamespace(ids=[0] * N), memory_wait_until=0.0
    )
    return r._chunk_refusal(row, N)


def _row():
    return SimpleNamespace(
        done=0, req=SimpleNamespace(ids=[0] * N), memory_wait_until=0.0
    )


def test_a_chunk_waits_without_holding_the_thread_and_runs_when_room_is_there(slow):
    m, disk, gate = slow
    row, r = _row(), _runner(m, _Gate(m))
    t0 = time.monotonic()
    for _ in range(3):  # three steps: asked again, nothing more is shed
        assert _chunk(m, row, r) is CHUNK_WAIT
    assert time.monotonic() - t0 < 1 and len(m._exact_cache) == 2
    gate.set()
    disk.flush()
    assert _chunk(m, row, r) is None
    assert row.memory_wait_until == 0.0 and len(m._exact_cache) == 2


def test_past_the_wait_idle_checkpoints_go_before_the_request_does(slow):
    # H63: the writer is slow and the tier still has idle entries: the request ran before and still runs
    m, disk, gate = slow
    row, r = _row(), _runner(m, _Gate(m))
    assert _chunk(m, row, r) is CHUNK_WAIT
    row.memory_wait_until = time.monotonic() - 1
    r.memory_gate.available = lambda: (
        0 if len(m._exact_cache) > 1 else _bytes()
    )  # room only once another idle entry is gone
    assert _chunk(m, row, r) is None
    assert len(m._exact_cache) <= 1


def test_a_hopeless_chunk_is_refused_after_the_wait(slow):
    m, disk, gate = slow
    row, r = _row(), _runner(m, _Gate(m))
    r.memory_gate.available = lambda: 0
    assert _chunk(m, row, r) is CHUNK_WAIT
    row.memory_wait_until = time.monotonic() - 1
    # H64: what the last shed just handed over gets its one more wait, then the request ends
    assert _chunk(m, row, r) is CHUNK_WAIT
    row.memory_wait_until = time.monotonic() - 1
    assert isinstance(_chunk(m, row, r), Exception)


def test_a_shed_that_frees_nothing_is_not_repeated(slow, monkeypatch):
    m, disk, gate = slow
    gate.set()
    monkeypatch.setattr(batch_runner.mx, "get_active_memory", lambda: 1 << 40)
    mem = SimpleNamespace(pressure_shortfall=lambda: _bytes(), sheds=0, shed_bytes=0)
    r = _runner(m, mem)
    for _ in range(4):
        r._last_shed = 0.0
        r._shed_under_pressure()
        disk.flush()
    assert mem.sheds == 1 and len(m._exact_cache) == 2


def test_the_ledger_is_not_told_that_coming_bytes_need_another_shed(slow):
    m, disk, gate = slow
    assert reclaim_apc(m, _bytes()) == _bytes()
    assert reclaim_apc(m, _bytes()) == 0 and len(m._exact_cache) == 2
    gate.set()
    disk.flush()
    assert reclaim_apc(m, _bytes()) == _bytes()


def test_a_shed_that_worked_does_not_delay_the_next_shortage(slow, monkeypatch):
    # H64: files already on disk are freed inside shed_ram; the reading taken after it was already the low one
    m, disk, gate = slow
    gate.set()
    active = [1 << 40]
    monkeypatch.setattr(batch_runner.mx, "get_active_memory", lambda: active[0])
    shed = m.shed_ram

    def freeing(want):
        got = shed(want)
        disk.flush()
        active[0] -= got
        return got

    m.shed_ram = freeing
    mem = SimpleNamespace(pressure_shortfall=lambda: _bytes(), sheds=0, shed_bytes=0)
    r = _runner(m, mem)
    for _ in range(3):
        r._last_shed = 0.0
        r._shed_under_pressure()
    assert mem.sheds == 3 and not m._exact_cache
