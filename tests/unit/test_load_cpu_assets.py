"""A tokenizer/processor load cannot occupy the thread serving another model (B-558)."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")

from yunshu_engine import engine_load  # noqa: E402
from yunshu_engine.engine import Engine  # noqa: E402


def _engine(tmp_path, monkeypatch, *, vision=False):
    (tmp_path / "config.json").write_text("{}")
    eng = Engine(str(tmp_path))
    config = {"vision_config": {"width": 1}} if vision else {}
    hooks = SimpleNamespace(
        tokenizer_dir=lambda p, **kw: p, prefill_window_layers=lambda lm: ()
    )
    monkeypatch.setattr("mlx_lm.utils.load_config", lambda p: config)
    monkeypatch.setattr(engine_load.registry, "load_hooks", lambda c: hooks)
    monkeypatch.setattr(engine_load.registry, "chat_encoder", lambda c: None)
    monkeypatch.setattr(engine_load.remote_code, "install", lambda: None)
    monkeypatch.setattr("yunshu_engine.image_processor_fixes.install", lambda: None)
    monkeypatch.setattr(eng, "prefetch_weights", lambda handed=None: None)
    monkeypatch.setattr(eng, "_resolve_estream_resident", lambda p: 0.0)
    monkeypatch.setattr(eng, "_preflight_memory", lambda p: None)
    monkeypatch.setattr(eng, "_classified_text_only", lambda p: not vision)
    monkeypatch.setattr(eng, "_text_kv_format", lambda *a, **kw: "bf16")
    monkeypatch.setattr(eng, "_setup_text_only", lambda p: None)
    monkeypatch.setattr(eng, "_resolve_reasoning_channel_ids", lambda: None)
    monkeypatch.setattr(eng, "_quantize_language_model", lambda: None)
    monkeypatch.setattr(eng, "_chat_profile", lambda: None)
    monkeypatch.setattr("yunshu_engine.kernels.prefill_window.install", lambda *a: None)
    monkeypatch.setattr(
        "yunshu_engine.arch.plan_build.register_checkpoint_config", lambda *a: None
    )
    monkeypatch.setattr(
        "yunshu_engine.reasoning_parser.declare_reasoning_format", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        "yunshu_engine.runner_build.build_batch_runner",
        lambda *a: SimpleNamespace(gc_guard=None),
    )
    monkeypatch.setattr(engine_load.gc_policy, "install", lambda p: None)
    monkeypatch.setattr(eng, "_schedule_calibration", lambda: None)
    monkeypatch.setattr(
        "yunshu_engine.tool_call_grammar.prewarm_for_engine", lambda e: None
    )

    def model(p):
        eng._hooks = hooks
        return SimpleNamespace(language_model=object())

    monkeypatch.setattr(eng, "_load_vision_model", model)

    async def nothing():
        pass

    monkeypatch.setattr(eng, "_load_probe", nothing)
    monkeypatch.setattr(eng, "_warm_prompt_prefill", nothing)
    return eng


@pytest.mark.parametrize("asset", ["tokenizer", "processor"])
def test_slow_cpu_asset_load_keeps_the_serving_executor_available(
    tmp_path, monkeypatch, asset
):
    entered, release = threading.Event(), threading.Event()
    threads = []
    eng = _engine(tmp_path, monkeypatch, vision=asset == "processor")

    def slow(*a, **kw):
        threads.append(threading.current_thread().name)
        entered.set()
        assert release.wait(10)
        return object()

    monkeypatch.setattr(
        "mlx_lm.utils.load_tokenizer",
        slow if asset == "tokenizer" else lambda *a, **kw: object(),
    )
    monkeypatch.setattr("mlx_vlm.utils.load_processor", slow)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="serving") as executor:
        eng._executor = executor

        async def run():
            task = asyncio.create_task(eng.start())
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                # The barrier stays shut: no wall-clock timing claim. An ordinary decode
                # atom queued on the single serving executor must complete meanwhile.
                atom = executor.submit(lambda: "next token")
                done = await asyncio.to_thread(lambda: atom.result(timeout=1))
                assert done == "next token"
            finally:
                release.set()
                await task

        asyncio.run(run())
    assert threads[0].startswith("yunshu-weights")


def test_prefetched_assets_are_consumed_once_including_a_named_media_refusal(
    tmp_path, monkeypatch
):
    eng = _engine(tmp_path, monkeypatch, vision=True)
    tokenizer, calls = object(), []

    def load_tokenizer(*args, **kwargs):
        calls.append("tokenizer")
        return tokenizer

    def refused(*args, **kwargs):
        calls.append("processor")
        raise engine_load.remote_code.RemoteCodeRefusedError("processor.py")

    monkeypatch.setattr("mlx_lm.utils.load_tokenizer", load_tokenizer)
    monkeypatch.setattr("mlx_vlm.utils.load_processor", refused)
    with ThreadPoolExecutor(max_workers=1) as executor:
        eng._executor = executor
        asyncio.run(eng.start())
    assert calls == ["tokenizer", "processor"]
    assert eng._tokenizer is tokenizer and eng._processor is None
    assert "processor.py" in eng._media_refusal
    assert eng._prefetched_assets is None


def test_processor_construction_moves_but_shared_runtime_patches_stay_on_serving_thread(
    tmp_path, monkeypatch
):
    eng = _engine(tmp_path, monkeypatch, vision=True)
    on = {}
    monkeypatch.setattr("mlx_lm.utils.load_tokenizer", lambda *a, **kw: object())

    def processor(*a, **kw):
        on["processor"] = threading.current_thread().name
        return object()

    def patches():
        on["patches"] = threading.current_thread().name

    monkeypatch.setattr("mlx_vlm.utils.load_processor", processor)
    monkeypatch.setattr("yunshu_engine.image_processor_fixes.install", patches)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="serving") as executor:
        eng._executor = executor
        asyncio.run(eng.start())
    assert on["processor"].startswith("yunshu-weights")
    assert on["patches"].startswith("serving")


def test_cancelled_cpu_constructor_cannot_publish_after_disposal(tmp_path, monkeypatch):
    eng = _engine(tmp_path, monkeypatch)
    entered, release = threading.Event(), threading.Event()
    stopped = threading.Event()

    def slow(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return object()

    async def stop():
        stopped.set()

    monkeypatch.setattr("mlx_lm.utils.load_tokenizer", slow)
    monkeypatch.setattr(eng, "stop", stop)
    with ThreadPoolExecutor(max_workers=1) as executor:
        eng._executor = executor

        async def run():
            task = asyncio.create_task(eng.start())
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert eng._reading_stop.is_set()
                assert not stopped.is_set()
            finally:
                release.set()
            assert await asyncio.to_thread(stopped.wait, 5)

        asyncio.run(run())
    assert eng._prefetched_assets is None
    assert eng._model is None and eng._tokenizer is None


@pytest.mark.parametrize("busy", [False, True])
def test_load_probe_trims_the_global_buffer_pool_only_when_nobody_is_serving(
    tmp_path, monkeypatch, busy
):
    eng = _engine(tmp_path, monkeypatch)
    eng._tokenizer, eng._batch_runner = object(), object()
    cleared = []

    async def generate(*args, **kwargs):
        return None

    monkeypatch.setattr(eng, "_generate_vlm_runner_text", generate)
    monkeypatch.setattr(eng, "_probe_prompt_ids", lambda: [1, 2])
    monkeypatch.setattr(eng, "_runner_kwargs", lambda **kw: kw)
    monkeypatch.setattr(
        "yunshu_engine.mlx_executor.sync_and_clear_cache", lambda: cleared.append(1)
    )
    monkeypatch.setattr(
        "yunshu_engine.memory_ledger.get_ledger",
        lambda: SimpleNamespace(working=lambda **kw: busy),
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        eng._executor = executor
        asyncio.run(Engine._load_probe(eng))
    assert cleared == ([] if busy else [1])
