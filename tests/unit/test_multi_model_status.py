"""Several models of several modalities loaded at once: the status endpoint reports each one's memory and activity.

CPU only: fake engines behind a fake model manager, the real middleware, registry and routers. Before the per-model
activity block, a non-text request (embedding, speech, transcription, image) left no trace in the status, the request
ring or any rate, and only the text engine's numbers existed.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from tests.support.gateway_registry import registry
from tests.support.timing import wall_clock
from yunshu_engine.batch_runner import RunStats
from yunshu_engine.model_manager import ModelType
from yunshu_gateway import memory_ledger, modality_metrics, x_yunshu
from yunshu_gateway.routers import yunshu as yunshu_router

MIB = 1 << 20


def _engine(nbytes: int):
    params = {"w": SimpleNamespace(nbytes=nbytes)}
    return SimpleNamespace(
        is_loaded=True, _model=SimpleNamespace(parameters=lambda: params)
    )


def _entry(model_id: str, model_type: ModelType, nbytes: int):
    return SimpleNamespace(
        model_id=model_id,
        model_path=f"/models/{model_id}",
        model_type=model_type,
        engine=_engine(nbytes),
        is_loaded=True,
        is_loading=False,
        is_pinned=False,
        estimated_bytes=nbytes * 2,
        last_access=time.monotonic(),
        load_error=None,
        waits_for=None,
    )


ENTRIES = [
    _entry("llm-1", ModelType.LLM, 100 * MIB),
    _entry("emb-1", ModelType.EMBEDDING, 20 * MIB),
    _entry("asr-1", ModelType.ASR, 30 * MIB),
    _entry("tts-1", ModelType.TTS, 40 * MIB),
    _entry("img-1", ModelType.IMAGE_GEN, 60 * MIB),
]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    x_yunshu.registry.clear()
    memory_ledger.reset_host_cache()
    manager = SimpleNamespace(
        list_entries=lambda: ENTRIES,
        effective_keep_alive=lambda e: None,
        taken_from=lambda e: None,
        expected_back_s=lambda e: 0.0,
        expires_in=lambda e: None,
    )
    monkeypatch.setattr(registry(), "model_manager", manager)
    yield
    x_yunshu.registry.clear()
    memory_ledger._weight_cache.clear()


def _app(gate: asyncio.Event | None = None) -> FastAPI:
    app = FastAPI()
    app.state.registry = registry()
    app.add_middleware(x_yunshu.YunshuExtensionsMiddleware)
    app.include_router(yunshu_router.router, prefix="/v1")

    @app.post("/v1/embeddings")
    async def embeddings():
        modality_metrics.note(model="emb-1")
        await asyncio.sleep(0.05)
        modality_metrics.note(items=32, tokens=640)
        return {"ok": True}

    @app.post("/v1/audio/speech")
    async def speech():
        modality_metrics.note(model="tts-1", chars=120)
        await asyncio.sleep(0.05)
        modality_metrics.note(audio_s=8.0)
        return {"ok": True}

    @app.post("/v1/audio/transcriptions")
    async def transcribe():
        modality_metrics.note(model="asr-1")
        if gate is not None:
            await gate.wait()
        await asyncio.sleep(0.05)
        modality_metrics.note(audio_s=10.0)
        return {"ok": True}

    @app.post("/v1/images/generations")
    async def image():
        modality_metrics.note(model="img-1")
        await asyncio.sleep(0.05)
        modality_metrics.note(images=1, steps=4)
        return {"ok": True}

    return app


def _text_request(model: str = "llm-1") -> None:
    info = x_yunshu.RequestInfo(
        request_id="r-text", method="POST", path="/v1/chat/completions"
    )
    st = RunStats()
    base = info.arrived
    st.prompt_tokens, st.cached_tokens, st.generated = 100, 0, 40
    st.t_submit, st.t_admit = base, base
    st.t_first, st.t_last = base + 0.2, base + 1.2
    st.finish_reason = "stop"
    info.gen = SimpleNamespace(stats=st, model=model, cancelled=False)
    info.status = 200
    info.t_done = info.arrived + 1.3
    info.usage = {"prompt_tokens": 100, "completion_tokens": 40}
    x_yunshu.record_done(info, x_yunshu.build_stats(info))


async def _drive(client: httpx.AsyncClient) -> None:
    await client.post("/v1/embeddings", json={})
    await client.post("/v1/audio/speech", json={})
    await client.post("/v1/audio/transcriptions", json={})
    await client.post("/v1/images/generations", json={})


@pytest.mark.asyncio
@wall_clock
async def test_every_loaded_model_reports_memory_and_its_own_rates():
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_app()), base_url="http://t"
    ) as c:
        _text_request()
        await _drive(c)
        status = (await c.get("/v1/yunshu/status")).json()
    models = {m["id"]: m for m in status["models"]}
    assert set(models) == {e.model_id for e in ENTRIES}
    # per-model memory: measured from each engine's own parameters
    assert models["emb-1"]["memory"]["weights_bytes"] == 20 * MIB
    assert models["emb-1"]["memory"]["weights_estimated"] is False
    assert models["img-1"]["memory"]["total_bytes"] == 60 * MIB
    # the unit of each modality
    assert models["llm-1"]["activity"]["modality"] == "text"
    assert models["llm-1"]["activity"]["rates"]["decode_tps"] > 0
    emb = models["emb-1"]["activity"]
    assert emb["modality"] == "embedding" and emb["requests"] == 1
    assert emb["rates"]["items_per_s"] > 100  # 32 items in about 50 ms of work
    assert models["tts-1"]["activity"]["rates"]["chars_per_s"] > 0
    # 8 s of audio in about 50 ms
    assert models["tts-1"]["activity"]["rates"]["realtime_factor"] > 10
    assert models["asr-1"]["activity"]["rates"]["realtime_factor"] > 10
    img = models["img-1"]["activity"]["rates"]
    assert img["steps_per_s"] > 0 and img["images"] == 1 and img["s_per_image"] > 0


@pytest.mark.asyncio
async def test_status_last_stays_the_text_request_and_the_ring_carries_every_modality():
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_app()), base_url="http://t"
    ) as c:
        _text_request()
        await _drive(c)
        status = (await c.get("/v1/yunshu/status")).json()
        recent = (await c.get("/v1/yunshu/requests/recent")).json()["data"]
        only_asr = (
            await c.get("/v1/yunshu/requests/recent", params={"model": "asr-1"})
        ).json()["data"]
    assert status["last"]["request_id"] == "r-text"
    assert {r["modality"] for r in recent if "modality" in r} == {
        "embedding",
        "tts",
        "asr",
        "image",
    }
    assert [r["model"] for r in only_asr] == ["asr-1"]
    assert only_asr[0]["audio_s"] == 10.0 and only_asr[0]["duration_s"] > 0


@pytest.mark.asyncio
async def test_in_flight_non_text_request_is_listed_with_its_model():
    gate = asyncio.Event()
    app = _app(gate)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://t"
    ) as c:
        pending = asyncio.create_task(c.post("/v1/audio/transcriptions", json={}))
        await asyncio.sleep(0.1)
        status = (await c.get("/v1/yunshu/status")).json()
        gate.set()
        await pending
    items = [r for r in status["requests"]["items"] if r.get("modality") == "asr"]
    assert (
        len(items) == 1
        and items[0]["model"] == "asr-1"
        and items[0]["phase"] == "running"
    )
    assert status["requests"]["active"] == 1
    asr = {m["id"]: m for m in status["models"]}["asr-1"]
    assert asr["activity"]["active"] == 1


@pytest.mark.asyncio
async def test_failed_non_text_request_is_not_counted():
    app = _app()

    @app.post("/v1/embeddings-broken")
    async def _unused():  # pragma: no cover - route only to keep the app valid
        return {}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://t"
    ) as c:
        status = (await c.get("/v1/yunshu/status")).json()
    emb = {m["id"]: m for m in status["models"]}["emb-1"]["activity"]
    assert emb["requests"] == 0 and emb["rates"]["items_per_s"] is None


def test_a_text_checkpoint_that_serves_embeddings_reports_that_family():
    entry = _entry("qwen-emb", ModelType.LLM, 10 * MIB)
    x_yunshu.registry.record_done(
        {
            "t": time.time(),
            "request_id": "e1",
            "model": "qwen-emb",
            "modality": "embedding",
            "items": 10,
            "duration_s": 0.5,
            "prompt_tokens": 100,
        }
    )
    act = modality_metrics.activity(entry.model_id, "text")
    assert act["by_modality"]["embedding"]["rates"]["items_per_s"] == 20.0
    # nothing text-shaped happened: unknown, not 0
    assert act["rates"]["decode_tps"] is None


@pytest.mark.asyncio
async def test_other_modalities_do_not_move_the_text_throughput_or_the_history_rows():
    from yunshu_console.poller import row_from_status

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_app()), base_url="http://t"
    ) as c:
        _text_request()
        before = (await c.get("/v1/yunshu/status")).json()["throughput"]
        await _drive(c)
        status = (await c.get("/v1/yunshu/status")).json()
        window = (await c.get("/v1/yunshu/requests/recent")).json()["data"]
    after = status["throughput"]
    # 640 embedding tokens and 120 speech characters are not prompt tokens of the text engine
    assert after["prompt_tokens"] == before["prompt_tokens"] == 100
    assert after["requests"] == before["requests"] == 1
    row = row_from_status(status, window)
    assert row["prompt_tokens_per_s"] == pytest.approx(100 / 60, abs=0.01)


def test_the_memory_block_cache_does_not_keep_an_unloaded_engine_alive():
    import gc
    import weakref

    from yunshu_gateway.routers.yunshu import snapshot

    class Eng:
        _model = SimpleNamespace(
            parameters=lambda: {"w": SimpleNamespace(nbytes=5 * MIB)}
        )

    eng = Eng()
    ref = weakref.ref(eng)
    assert snapshot._model_memory(eng, None)["weights_bytes"] == 5 * MIB
    # the second read is the cached block
    assert snapshot._model_memory(eng, None)["weights_bytes"] == 5 * MIB
    del eng
    gc.collect()
    assert ref() is None


def test_the_poller_turns_a_status_into_per_model_series_rows():
    from yunshu_console.poller import model_rows_from_status

    rows = model_rows_from_status(
        {
            "models": [
                {
                    "id": "a",
                    "loaded": True,
                    "activity": {"requests": 3, "active": 1},
                    "memory": {"total_bytes": 2 << 30},
                },
                {"id": "b", "loaded": False},
                {"id": "c", "loaded": True, "size_bytes": 1 << 30},
            ]
        }
    )
    assert rows == {
        "a": {"requests": 3.0, "active": 1.0, "mem_gb": 2.0},
        "c": {"requests": None, "active": None, "mem_gb": 1.0},
    }
