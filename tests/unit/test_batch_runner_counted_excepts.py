"""The batch runner's swallowed failures that change behaviour are counted (and warned), not debug-only."""

from concurrent.futures import Future
from types import SimpleNamespace

import mlx.core as mx  # noqa: F401  (batch_runner imports it)
import pytest

from yunshu_engine import fallbacks, idle_memory
from yunshu_engine.batch_runner import BatchRunner


@pytest.fixture(autouse=True)
def _clean():
    fallbacks.reset()
    yield
    fallbacks.reset()


def _count(kind):
    return fallbacks.counts().get(kind, {}).get("count", 0)


def test_failed_source_key_counts_and_falls_back_to_pixels():
    fut: Future = Future()
    fut.set_exception(RuntimeError("digest worker died"))
    apc = SimpleNamespace(hash_image_payload=lambda pixel_values: 7)
    assert BatchRunner._image_hash(apc, object(), fut) == 7
    assert _count("apc_source_key_failed") == 1


def test_failed_processor_fingerprint_counts():
    runner = object.__new__(BatchRunner)

    class Bad:
        def to_dict(self):
            raise ValueError("no config")

    runner.processor = Bad()
    assert runner._processor_fingerprint() is None
    assert _count("apc_proc_fingerprint_failed") == 1


def test_memory_gate_failure_counts_and_admits():
    runner = object.__new__(BatchRunner)

    class Gate:
        def estimate(self, *a):
            raise RuntimeError("gate broke")

    runner.memory_gate = Gate()
    job = SimpleNamespace(mem_est=0, ids=[1], max_tokens=4, terminal=False)
    assert runner._memory_wait(job, []) is False
    assert _count("memory_gate_failed") == 1


def test_wired_hold_failure_counts(monkeypatch):
    runner = object.__new__(BatchRunner)
    runner._wired_sized = (
        True  # skip the one-time sizing log (no model on a bare object)
    )

    def boom():
        raise OSError("sysctl refused")

    monkeypatch.setattr(idle_memory, "hold_wired_for_generation", boom)
    runner._hold_wired_limit()
    assert _count("wired_hold_failed") == 1


def test_a_hold_that_keeps_failing_warns_once_and_keeps_no_exception(
    monkeypatch, caplog
):
    """A record that keeps the exception keeps the slice's frames, and with them the engine and its weights."""
    fallbacks.reset()
    runner = object.__new__(BatchRunner)
    runner._wired_sized = True

    def boom(reason):
        raise KeyError("max_recommended_working_set_size")

    monkeypatch.setattr(idle_memory, "hold_wired_for_generation", boom)
    with caplog.at_level("WARNING"):
        for _ in range(3):
            runner._hold_wired_limit()
    records = [r for r in caplog.records if "wired" in r.getMessage()]
    assert len(records) == 1 and not records[0].exc_info
    assert not any(isinstance(a, BaseException) for a in records[0].args)
    assert _count("wired_hold_failed") == 3
