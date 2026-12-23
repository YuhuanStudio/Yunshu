"""One executor choice for every non-LLM engine: GPU = the MLX thread, ANE / CPU = a dedicated worker that is
never the MLX thread, a typed reason (never a silent fallback) for a device the engine has no backend for, and the
cancel contract holding on an off-thread call."""

from __future__ import annotations

import asyncio
import logging
import threading
import time

import pytest

from yunshu_engine import aux_executor, settings
from yunshu_engine.aux_executor import (
    PlacementSyntaxError,
    executor_for,
    parse_placement,
    resolve,
)
from yunshu_engine.modality_engine import ModalityEngine


class _Engine(ModalityEngine):
    modality = "ocr"
    supported_devices = ("gpu", "cpu")

    @property
    def is_loaded(self) -> bool:
        return True

    def _load_sync(self) -> None:
        pass

    def _release(self) -> None:
        pass


class _GpuOnly(_Engine):
    modality = "asr"
    supported_devices = ("gpu",)


@pytest.fixture(autouse=True)
def _clean():
    aux_executor._logged.clear()
    yield
    aux_executor.shutdown_workers()
    aux_executor._logged.clear()


def _set(monkeypatch, value: str) -> None:
    real = settings.get

    def fake(name, *a, **k):
        return value if name == "YUNSHU_AUX_PLACEMENT" else real(name, *a, **k)

    monkeypatch.setattr(settings, "get", fake)


def test_parse_placement():
    assert parse_placement("") == {}
    assert parse_placement(None) == {}
    assert parse_placement(" OCR=ANE , embedding=cpu;asr=gpu") == {
        "ocr": "ane",
        "embedding": "cpu",
        "asr": "gpu",
    }


@pytest.mark.parametrize("bad", ["ocr", "ocr=", "=gpu", "video=gpu", "ocr=tpu"])
def test_parse_placement_is_loud(bad):
    with pytest.raises(PlacementSyntaxError):
        parse_placement(bad)


def test_resolve_honours_a_declared_backend():
    p = resolve("ocr", ("gpu", "ane"), {"ocr": "ane"})
    assert (p.device, p.honoured, p.reason) == ("ane", True, "")


def test_resolve_unsupported_is_typed_not_silent():
    p = resolve("asr", ("gpu",), {"asr": "cpu"})
    assert p.device == "gpu" and not p.honoured
    assert p.reason == "engine_has_no_cpu_backend"
    assert "requested=cpu unavailable=engine_has_no_cpu_backend" in p.engagement()


def test_default_is_the_mlx_executor():
    from yunshu_engine.mlx_executor import get_mlx_executor

    eng = _Engine("/x/model")
    assert eng.placement.device == "gpu"
    assert eng._executor is get_mlx_executor()


def test_cpu_placement_gets_a_worker_that_is_not_the_mlx_thread(monkeypatch):
    from yunshu_engine.mlx_executor import get_mlx_executor

    _set(monkeypatch, "ocr=cpu")
    eng = _Engine("/x/model")
    assert eng.placement.device == "cpu"
    assert eng._executor is not get_mlx_executor()
    name = eng._executor.submit(lambda: threading.current_thread().name).result()
    assert name.startswith("aux-cpu")
    # one worker per device, shared by every engine placed there
    assert executor_for("cpu") is eng._executor
    assert executor_for("ane") is not eng._executor


def test_unsupported_request_logs_the_typed_reason(monkeypatch, caplog):
    _set(monkeypatch, "asr=ane")
    with caplog.at_level(logging.INFO, logger=aux_executor.logger.name):
        eng = _GpuOnly("/x/model")
    assert eng.placement.device == "gpu"
    assert eng.placement.reason == "engine_has_no_ane_backend"
    lines = [
        r.getMessage() for r in caplog.records if "aux_placement" in r.getMessage()
    ]
    assert lines == [
        "aux_placement modality=asr device=gpu requested=ane unavailable=engine_has_no_ane_backend"
    ]


def test_bad_setting_fails_the_engine_build(monkeypatch):
    _set(monkeypatch, "ocr=quantum")
    with pytest.raises(PlacementSyntaxError):
        _Engine("/x/model")


def test_setting_is_a_documented_option_off_by_default():
    s = settings.REGISTRY["YUNSHU_AUX_PLACEMENT"]
    assert (
        s.stability != "experimental"
        and s.default == ""
        and s.default_source.startswith("off:")
    )


def test_off_thread_call_is_cancellable(monkeypatch):
    """The one cancel contract (``_run_cancellable``) holds on a dedicated worker: a running closure sees the flag, and
    a closure still queued behind it is dropped before it starts."""
    _set(monkeypatch, "ocr=cpu")
    eng = _Engine("/x/model")
    started = threading.Event()
    ran_second = threading.Event()

    def make_first(flag):
        def run():
            started.set()
            while not flag.is_set():
                time.sleep(0.005)
            raise asyncio.CancelledError

        return run

    def make_second(flag):
        def run():
            if flag.is_set():
                raise asyncio.CancelledError
            ran_second.set()

        return run

    async def main():
        cancel1, cancel2 = asyncio.Event(), asyncio.Event()
        t1 = asyncio.create_task(eng._run_cancellable(make_first, cancel1))
        t2 = asyncio.create_task(eng._run_cancellable(make_second, cancel2))
        await asyncio.get_running_loop().run_in_executor(None, started.wait, 2)
        cancel2.set()  # the queued one is cancelled while the first still runs
        await asyncio.sleep(0.1)
        cancel1.set()
        r1 = await asyncio.gather(t1, t2, return_exceptions=True)
        return r1

    t0 = time.monotonic()
    r1, r2 = asyncio.run(main())
    assert isinstance(r1, asyncio.CancelledError) and isinstance(
        r2, asyncio.CancelledError
    )
    assert not ran_second.is_set()
    assert time.monotonic() - t0 < 2


def test_a_gpu_job_never_waits_for_an_off_thread_job(monkeypatch):
    """The point of the dedicated worker: a slow ANE/CPU call does not hold the MLX thread."""
    from yunshu_engine.mlx_executor import get_mlx_executor

    _set(monkeypatch, "ocr=cpu")
    eng = _Engine("/x/model")
    gate = threading.Event()
    slow = eng._executor.submit(gate.wait, 5)
    t0 = time.monotonic()
    get_mlx_executor().submit(lambda: None).result(timeout=2)
    assert time.monotonic() - t0 < 4  # the other lane is held 5 s
    gate.set()
    slow.result(timeout=2)
