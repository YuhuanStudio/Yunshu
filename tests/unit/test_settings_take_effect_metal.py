"""The other half of ``test_settings_take_effect.py``: settings whose reader imports MLX (B-176). No GPU work is
done; on this Mac run it through gpuq."""

from __future__ import annotations

import asyncio
import types
from pathlib import Path

import pytest

pytest.importorskip("mlx.core")

from yunshu_engine import settings


@pytest.fixture(autouse=True)
def _clean():
    settings.clear_overrides()
    yield
    settings.clear_overrides()


def _set(monkeypatch, name: str, value) -> None:
    monkeypatch.setenv(name, str(value))


def test_orphan_grace_and_count(monkeypatch):
    """Grace 0: a disconnected request is not kept. The two numbers reach the adoption layer."""
    from yunshu_engine import engine_generate, orphan_adoption

    mixin = next(
        c
        for c in vars(engine_generate).values()
        if isinstance(c, type) and "_orphan_key" in vars(c)
    )
    fake = types.SimpleNamespace(model_name="m")
    _set(monkeypatch, "YUNSHU_ORPHAN_GRACE_SECONDS", 0)
    assert mixin._orphan_key(fake, "hi", {}, None) is None
    _set(monkeypatch, "YUNSHU_ORPHAN_GRACE_SECONDS", 9)
    assert mixin._orphan_key(fake, "hi", {}, None)

    seen = []

    async def run(key, start, cancel, grace, limit, parts=None, history=None):
        seen.append((grace, limit))
        return
        yield

    monkeypatch.setattr(orphan_adoption, "run", run)
    _set(monkeypatch, "YUNSHU_ORPHAN_MAX", 7)
    (stream,) = [
        v
        for k, v in vars(mixin).items()
        if callable(v) and "orphan_adoption.run(" in __import__("inspect").getsource(v)
    ]

    fake._orphan_key = lambda *_: "k"

    async def drain():
        fake._record_generation = lambda *a, **k: None
        try:
            async for _ in stream(fake, [{"role": "user", "content": "x"}], None, {}):
                pass
        except AttributeError:
            pass  # the accounting after the stream needs a whole engine

    asyncio.run(drain())
    assert seen == [(9.0, 7)]


def test_ssd_prefetch_can_be_turned_off(monkeypatch):
    from yunshu_engine.batch_runner import BatchRunner

    asked = []

    def extra_hash(job):
        asked.append(1)
        raise RuntimeError("stop here")

    runner = types.SimpleNamespace(
        apc_manager=object(),
        driver=object(),
        PREFETCH_HOLD_S=60.0,
        _driver_extra_hash=extra_hash,
    )
    job = types.SimpleNamespace(priority=0, cache_plan=None)
    _set(monkeypatch, "YUNSHU_APC_DISK_PREFETCH", 0)
    assert BatchRunner._disk_prefetch_wait(runner, job, []) is False and not asked
    _set(monkeypatch, "YUNSHU_APC_DISK_PREFETCH", 1)
    assert BatchRunner._disk_prefetch_wait(runner, job, []) is False and asked


@pytest.mark.parametrize("on", [True, False])
def test_ssd_tier_chunks(monkeypatch, tmp_path, on):
    from yunshu_engine.engine import Engine

    _set(monkeypatch, "YUNSHU_APC_DISK", 1)
    _set(monkeypatch, "YUNSHU_APC_DISK_DIR", tmp_path / "apc")
    _set(monkeypatch, "YUNSHU_APC_DISK_CHUNKS", int(on))
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "config.json").write_text("{}")
    fake = types.SimpleNamespace(
        _model_path=str(tmp_path / "m"),
        model_name="m",
        _apc_disk_namespace=lambda: "m",
    )
    disk = Engine._apc_disk_tier(fake)
    assert disk is not None
    assert (disk._chunks is not None) is on


def test_ple_read_threads(monkeypatch):
    from yunshu_engine.arch.qwen4 import ple_prefetch

    monkeypatch.setattr(ple_prefetch, "_RowReader", lambda table: None)
    _set(monkeypatch, "YUNSHU_PLE_READ_THREADS", 3)
    table = types.SimpleNamespace(_read_rows=None)
    assert ple_prefetch.PLEPrefetch(table, None)._threads == 3


def test_qsa_sparse_prefill_is_installed_only_when_on(monkeypatch):
    from yunshu_engine.arch.qwen4.hooks import Qwen4Hooks
    from yunshu_engine.arch.qwen4.kernels import qsa_sparse_prefill

    calls = []
    monkeypatch.setattr(qsa_sparse_prefill, "install", lambda: calls.append(1))
    for value, expected in (("0", 0), ("1", 1)):
        _set(monkeypatch, "YUNSHU_QSA_SPARSE_PREFILL", value)
        del calls[:]
        Qwen4Hooks.install_kernels(Qwen4Hooks.__new__(Qwen4Hooks))
        assert len(calls) == expected


def test_estream_planning_context(monkeypatch):
    from yunshu_engine import apc_manager, engine_load, expert_stream, memory_admission

    seen = {}

    def plan(config, **kw):
        seen.update(kw)
        return types.SimpleNamespace(share=0.0)

    monkeypatch.setattr(memory_admission, "plan_resident", plan)
    for module, name in (
        (memory_admission, "weights_bytes_on_disk"),
        (memory_admission, "default_reserve_bytes"),
        (memory_admission, "outside_metal_bytes"),
        (expert_stream, "experts_total"),
        (expert_stream, "layer_expert_bytes"),
        (apc_manager, "auto_memory_gb"),
    ):
        monkeypatch.setattr(module, name, lambda *a, **k: 1)
    mixin = next(
        c
        for c in vars(engine_load).values()
        if isinstance(c, type) and "_resolve_estream_resident" in vars(c)
    )
    fake = types.SimpleNamespace(
        _memory_total_bytes=lambda: 1 << 36,
        _config={},
        is_spec_model_type=lambda t: False,
    )
    _set(monkeypatch, "YUNSHU_ESTREAM_CONTEXT_TOKENS", 123456)
    mixin._resolve_estream_resident(fake, Path("/nonexistent"))
    assert seen["context_tokens"] == 123456


def test_idle_unload_time_to_live(monkeypatch, tmp_path):
    from fastapi import FastAPI

    from yunshu_gateway import lifespan

    _set(monkeypatch, "YUNSHU_MULTI_MODEL", 1)
    _set(monkeypatch, "YUNSHU_HF_CACHE_MODELS", 0)
    _set(monkeypatch, "YUNSHU_MODEL_TTL_SECONDS", 42)
    monkeypatch.setattr(lifespan, "MODELS_DIR", str(tmp_path))
    app = FastAPI()
    from yunshu_gateway.registry import EngineRegistry

    app.state.registry = EngineRegistry()

    async def run():
        async with lifespan.lifespan(app):
            return app.state.registry.model_manager.ttl_seconds

    assert asyncio.run(run()) == 42
