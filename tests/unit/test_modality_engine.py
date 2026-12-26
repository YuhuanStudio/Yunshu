"""ModalityEngine: every non-LLM engine shares one start/stop that releases memory."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import mlx.nn as nn
import pytest

from yunshu_engine import mlx_executor
from yunshu_engine.gemma_embedding_engine import GemmaEmbeddingEngine
from yunshu_engine.image_engine import ImageGenEngine
from yunshu_engine.modality_engine import ModalityEngine
from yunshu_engine.ocr_engine import OCREngine
from yunshu_engine.scoring_engine import TextScoringEngine
from yunshu_engine.vl_embedding_engine import VLEmbeddingEngine


@pytest.fixture
def cache_clears(monkeypatch):
    calls = []
    monkeypatch.setattr(mlx_executor, "sync_and_clear_cache", lambda: calls.append(1))
    return calls


class _Fake(ModalityEngine):
    def __init__(self, fail=False):
        super().__init__("/models/fake/")
        self.model = None
        self.fail = fail
        self.releases = 0

    @property
    def is_loaded(self):
        return self.model is not None

    def _load_sync(self):
        self.model = object()
        if self.fail:
            raise RuntimeError("weights missing")

    def _release(self):
        self.releases += 1
        self.model = None


def test_start_loads_once_and_stop_releases_then_clears_the_cache(cache_clears):
    async def go():
        e = _Fake()
        await e.start()
        await e.start()
        assert e.is_loaded and e._running and e.model_name == "fake"
        await e.stop()
        await e.stop()  # idempotent
        return e

    e = asyncio.run(go())
    assert not e.is_loaded and e.releases == 1 and len(cache_clears) == 1


def test_failed_load_releases_the_partial_load(cache_clears):
    e = _Fake(fail=True)
    with pytest.raises(RuntimeError, match="weights missing"):
        asyncio.run(e.start())
    assert not e.is_loaded and not e._running and e.releases == 1
    assert len(cache_clears) == 1


def test_active_state_exists_however_the_engine_was_built():
    bare = _Fake.__new__(_Fake)
    assert bare.has_active_requests() is False
    bare._active_inc()
    assert bare.has_active_requests() is True
    assert _Fake().has_active_requests() is False  # no shared counter between instances


def _scoring(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]})
    )
    return TextScoringEngine(str(tmp_path))


ENGINES = {
    "image": (lambda p: ImageGenEngine("/m/z"), "_model"),
    "vl_embedding": (lambda p: VLEmbeddingEngine("/m/vl"), "_model"),
    "gemma": (lambda p: GemmaEmbeddingEngine("/m/g"), "_gemma"),
    "scoring": (_scoring, "_model"),
}


@pytest.mark.parametrize("name", sorted(ENGINES))
def test_stop_releases_resident_state_on_every_engine(name, tmp_path, cache_clears):
    make, attr = ENGINES[name]
    eng = make(tmp_path)
    setattr(eng, attr, object())
    eng._running = True
    assert eng.is_loaded
    asyncio.run(eng.stop())
    assert not eng.is_loaded
    assert getattr(eng, attr) is None
    assert len(cache_clears) == 1, "stop() must return the Metal buffer pool"


def test_audio_engines_use_the_shared_lifecycle(cache_clears):
    from yunshu_engine.asr_engine import ASREngine
    from yunshu_engine.tts_engine import TTSEngine

    for cls in (TTSEngine, ASREngine):
        eng = cls("/m/x")
        assert isinstance(eng, ModalityEngine)
        eng._model = object()
        eng._running = True
        asyncio.run(eng.stop())
        assert not eng.is_loaded
    assert len(cache_clears) == 2


def test_ocr_stop_releases_an_owned_engine_and_keeps_a_shared_one(cache_clears):
    class _Vlm:
        is_loaded = True
        _model = object()

        def __init__(self):
            self.stopped = False

        async def stop(self):
            self.stopped = True

    shared = _Vlm()
    eng = OCREngine("/m/ocr", shared_vlm=shared)
    asyncio.run(eng.start())
    assert eng.is_loaded
    asyncio.run(eng.stop())
    assert not shared.stopped and not eng.is_loaded and len(cache_clears) == 1

    owned = _Vlm()
    eng2 = OCREngine("/m/ocr")
    eng2._vlm, eng2._owns_vlm, eng2._running = owned, True, True
    asyncio.run(eng2.stop())
    assert owned.stopped and len(cache_clears) == 2


def test_every_started_engine_registers_an_idle_releaser_and_stop_removes_it(
    cache_clears,
):
    from yunshu_engine.memory_ledger import get_ledger

    async def go():
        e = _Fake()
        e._release_idle = lambda: 5  # type: ignore[method-assign]
        idle = get_ledger().idle()
        await e.start()
        assert idle._releasers[e._idle_owner]() == 5
        await e.stop()
        assert e._idle_owner not in idle._releasers

    asyncio.run(go())


def test_idle_trim_runs_a_non_llm_engines_releaser_and_counts_it(cache_clears):
    import time

    from yunshu_engine.idle_memory import IdleMemory
    from yunshu_engine.memory_ledger import get_ledger

    async def go():
        ledger = get_ledger()
        e = _Fake()
        e._release_idle = lambda: 11  # type: ignore[method-assign]
        ledger._idle = IdleMemory(
            lambda fn: fn(),
            ledger.busy,
            collect_after_s=0.01,
            trim_after_s=0.03,
            collect=lambda: None,
            trim=lambda: None,
            heartbeat_s=0,
        )
        await e.start()
        with ledger.activity():
            pass  # an image / speech / embedding request ended
        end = time.monotonic() + 3
        while ledger.idle().trims < 1 and time.monotonic() < end:
            await asyncio.sleep(0.01)
        c = ledger.idle().counters()["releasers"][e._idle_owner]
        await e.stop()
        return c

    assert asyncio.run(go()) == {"count": 1, "bytes": 11, "failures": 0}


def test_image_engine_drops_the_controlnet_when_idle():
    e = ImageGenEngine("/models/z-image/")
    assert e._release_idle() == 0
    e._controlled = SimpleNamespace(controlnet=nn.Linear(2, 2))
    assert e._release_idle() > 0
    assert e._controlled is None


def test_two_engines_of_one_model_name_keep_their_own_releasers(cache_clears):
    from yunshu_engine.memory_ledger import get_ledger

    async def go():
        a, b = _Fake(), _Fake()
        a._release_idle = lambda: 1  # type: ignore[method-assign]
        b._release_idle = lambda: 2  # type: ignore[method-assign]
        assert a._idle_owner != b._idle_owner and a.model_name == b.model_name
        idle = get_ledger().idle()
        await a.start()
        await b.start()
        # the old instance stopping must not unregister the new one's releaser
        await a.stop()
        assert (
            idle._releasers[b._idle_owner]() == 2
            and a._idle_owner not in idle._releasers
        )
        await b.stop()

    asyncio.run(go())


def test_the_idle_registry_does_not_keep_a_dropped_engine_alive(cache_clears):
    import gc
    import weakref

    from yunshu_engine.memory_ledger import get_ledger

    class Eng(_Fake):
        def _release_idle(self):
            return 3

    async def go():
        e = Eng()
        await e.start()
        ref, owner = weakref.ref(e), e._idle_owner
        del e  # dropped without stop()
        gc.collect()
        return ref, owner

    ref, owner = asyncio.run(go())
    idle = get_ledger().idle()
    assert ref() is None
    idle._run_releasers()
    assert owner not in idle._releasers and owner not in idle.released


def test_unregistering_never_creates_idle_state_on_a_closed_ledger():
    from yunshu_engine.memory_ledger import MemoryLedger

    ledger = MemoryLedger.__new__(MemoryLedger)
    ledger._lock = __import__("threading").RLock()
    ledger._idle = None
    ledger.unregister_idle_releaser("x:y")
    assert ledger._idle is None


def test_decision_engine_shares_the_modality_lifecycle(cache_clears, tmp_path):
    """The head-carrying decision engine is a ModalityEngine: one start / stop, one in-flight counter, one cancel
    contract (it kept a private copy of each)."""
    from yunshu_engine.decision_engine import DecisionEngine

    assert issubclass(DecisionEngine, ModalityEngine)
    assert DecisionEngine.start is ModalityEngine.start
    assert DecisionEngine.stop is ModalityEngine.stop
    assert DecisionEngine.needs_kv is False

    async def go():
        e = DecisionEngine(str(tmp_path / "clef"))
        e._model, e._head, e._lm_head = object(), object(), object()
        assert e.is_loaded and e.model_name == "clef"
        await e.stop()
        return e

    e = asyncio.run(go())
    assert not e.is_loaded and e._head is None and e._lm_head is None
    assert len(cache_clears) == 1


def test_scoring_engine_has_no_private_executor_runner():
    """Scoring ran its closures through its own shield-and-count ``_run``; it is ``run_on_mlx`` now (ledger
    admission and the same cancel contract as every other engine)."""
    assert not hasattr(TextScoringEngine, "_run")
