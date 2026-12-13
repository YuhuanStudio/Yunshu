"""SPEC-36: one stepped-STT path (Pacer, family registry), the family matchers, Whisper's source rewrite failing closed, Cohere's language handling and the engine driving a registered family one task per step (no MLX)."""

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from yunshu_engine import asr_engine, stt_steps
from yunshu_engine.vad import EnergyVAD


def test_pacer_budget_counts_only_the_tasks_own_work():
    p = stt_steps.Pacer(0.0)
    assert p.due()
    p = stt_steps.Pacer(3600.0)
    assert not p.due()
    # one rule for every family: the clock restarts when the generator is resumed, so the time the main LLM ran while
    # it was parked is not charged to the next slice
    p = stt_steps.Pacer(0.03)
    time.sleep(0.04)
    assert p.due()  # a slice of its own work has passed: yield now
    time.sleep(0.04)  # ... parked: the main LLM runs
    p.reset()  # resumed
    assert not p.due()  # the parked 40 ms are not in the next slice
    time.sleep(0.04)
    assert p.due()


def test_plan_is_none_without_a_family_or_with_slicing_off():
    class Other: ...

    assert stt_steps.find(Other()) is None
    assert stt_steps.plan(Other(), "a.wav", {}, 0.04) is None

    fam = stt_steps.Family(
        "x", lambda m: True, lambda m, a, k: True, lambda m, a, s, k: iter(())
    )
    orig = stt_steps.families
    try:
        stt_steps.families = lambda: [fam]  # type: ignore[assignment]
        assert stt_steps.plan(object(), "a.wav", {}, 0.0) is None  # slice off
        assert stt_steps.plan(object(), "a.wav", {}, 0.04) is not None
    finally:
        stt_steps.families = orig  # type: ignore[assignment]


def test_every_module_declares_a_family():
    names = [f.name for f in stt_steps.families()]
    assert names == ["qwen3_asr", "whisper", "cohere_asr_v2"]


def test_whisper_rewrite_fails_closed_when_upstream_changes():
    from yunshu_engine import whisper_steps

    with pytest.raises(RuntimeError, match="whisper source changed"):
        whisper_steps._sub("x = 1\n", (("y = 2", "y = 3"),))
    with pytest.raises(RuntimeError, match="whisper source changed"):
        whisper_steps._sub("a\na\n", (("a", "b"),))  # twice is as bad as never


def test_whisper_family_matches_only_the_whisper_model_class():
    from yunshu_engine import whisper_steps

    class Model:
        pass

    Model.__module__ = "mlx_audio.stt.models.whisper.whisper"
    assert whisper_steps.FAMILY.matches(Model())
    Other = type("Model", (), {"__module__": "mlx_audio.stt.models.parakeet.parakeet"})
    assert not whisper_steps.FAMILY.matches(Other())
    assert whisper_steps.FAMILY.supported(Model(), "a.wav", {"temperature": 0.0})
    assert not whisper_steps.FAMILY.supported(Model(), "a.wav", {"stream": True})
    assert not whisper_steps.FAMILY.supported(Model(), "a.wav", {"verbose": True})
    assert not whisper_steps.FAMILY.supported(Model(), b"raw", {})


def test_cohere_language_normalised_and_unsupported_is_the_callers_error():
    from yunshu_engine.cohere_steps import normalize_language

    assert normalize_language(None) == "auto"
    assert normalize_language("auto") == "auto"
    assert normalize_language("und") == "auto"
    assert normalize_language("zh-CN") == "zh"
    assert normalize_language("ZH_tw") == "zh"
    assert normalize_language("En") == "en"
    with pytest.raises(ValueError, match="not supported"):
        normalize_language("sw")


def test_cohere_family_is_selected_by_module_and_takes_files_only():
    from yunshu_engine import cohere_steps

    M = type(
        "Model", (), {"__module__": "mlx_audio.stt.models.cohere_asr_v2.cohere_asr_v2"}
    )
    assert cohere_steps.FAMILY.matches(M())
    V1 = type("Model", (), {"__module__": "mlx_audio.stt.models.cohere_asr.cohere_asr"})
    assert not cohere_steps.FAMILY.matches(V1())
    assert cohere_steps.FAMILY.supported(M(), "a.wav", {"language": "en"})
    assert not cohere_steps.FAMILY.supported(M(), b"x", {})
    assert not cohere_steps.FAMILY.supported(M(), "a.wav", {"stream": True})


def _wav(path):
    import wave

    pcm = np.full(16000, 0.5 * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.tobytes())


def _engine(model):
    eng = asr_engine.ASREngine.__new__(asr_engine.ASREngine)
    eng._model = model
    eng._vad = EnergyVAD()
    eng._executor = ThreadPoolExecutor(max_workers=1)
    eng._stats_lock = threading.Lock()
    eng._transcribe_count = 0
    eng._total_transcribe_ms = 0.0
    eng.tasks = 0

    async def run_on_mlx(fn, *args, workspace=0):
        eng.tasks += 1
        await asyncio.sleep(0)
        return fn(*args)

    eng.run_on_mlx = run_on_mlx
    return eng


@pytest.mark.asyncio
async def test_engine_slices_a_registered_family_without_naming_it(
    tmp_path, monkeypatch
):
    p = tmp_path / "a.wav"
    _wav(p)
    seen = {}

    class Model:
        def generate(self, path, **kw):
            raise AssertionError("the family's generator must run, not generate")

    def steps(model, audio, slice_s, kwargs):
        seen.update(audio=audio, slice_s=slice_s, kwargs=dict(kwargs))
        for _ in range(3):
            yield
        return SimpleNamespace(
            text="stepped", language="en", segments=[], total_time=0.1
        )

    fam = stt_steps.Family("fake", lambda m: True, lambda m, a, k: True, steps)
    monkeypatch.setattr(stt_steps, "families", lambda: [fam])
    monkeypatch.setenv("YUNSHU_AUX_SLICE_MS", "40")
    eng = _engine(Model())
    out = await eng.transcribe(
        str(p), language="en", temperature=0.0, timestamp_granularities=["word"]
    )
    eng._executor.shutdown(wait=True)
    assert out["text"] == "stepped"
    assert seen["slice_s"] == 0.04
    assert seen["kwargs"]["language"] == "en"
    assert seen["kwargs"]["temperature"] == 0.0
    assert seen["kwargs"]["word_timestamps"] is True
    assert eng.tasks == 1 + 4  # the generator, three yields and the final advance


@pytest.mark.asyncio
async def test_a_family_value_error_reaches_the_caller_as_a_value_error(
    tmp_path, monkeypatch
):
    """An unsupported language is the caller's error (the route answers 400), not an empty transcription."""
    p = tmp_path / "a.wav"
    _wav(p)

    def steps(model, audio, slice_s, kwargs):
        raise ValueError("language: 'sw' is not supported by this model")
        yield  # pragma: no cover

    fam = stt_steps.Family("fake", lambda m: True, lambda m, a, k: True, steps)
    monkeypatch.setattr(stt_steps, "families", lambda: [fam])
    monkeypatch.setenv("YUNSHU_AUX_SLICE_MS", "40")
    eng = _engine(object())
    with pytest.raises(ValueError, match="not supported"):
        await eng.transcribe(str(p), language="sw")
    eng._executor.shutdown(wait=True)


def test_model_card_lists_cohere_languages_and_features(tmp_path):
    from yunshu_engine import model_card

    card = model_card._audio(
        "asr", tmp_path, {"model_type": "cohere_asr_v2", "alignment_head_config": {}}
    )
    assert card["languages"][:3] == ["ar", "de", "el"] and len(card["languages"]) == 14
    assert card["language_detection"] is True and card["word_timestamps"] is True
    plain = model_card._audio("asr", tmp_path, {"model_type": "cohere_asr_v2"})
    assert plain["word_timestamps"] is False


def test_a_family_marked_always_also_runs_when_slicing_is_off():
    seen = {}

    def steps(model, audio, slice_s, kwargs):
        seen["slice_s"] = slice_s
        return iter(())

    plain = stt_steps.Family("p", lambda m: True, lambda m, a, k: True, steps)
    always = stt_steps.Family(
        "a", lambda m: True, lambda m, a, k: True, steps, always=True
    )
    orig = stt_steps.families
    try:
        stt_steps.families = lambda: [plain]  # type: ignore[assignment]
        assert stt_steps.plan(object(), "a.wav", {}, 0.0) is None
        stt_steps.families = lambda: [always]  # type: ignore[assignment]
        assert stt_steps.plan(object(), "a.wav", {}, 0.0) is not None
        assert seen["slice_s"] == float("inf")  # never due: one task when drained
    finally:
        stt_steps.families = orig  # type: ignore[assignment]


@pytest.mark.asyncio
async def test_engine_runs_an_always_family_in_one_task_when_slicing_is_off(
    tmp_path, monkeypatch
):
    p = tmp_path / "a.wav"
    _wav(p)

    class Model:
        def generate(self, path, **kw):
            raise AssertionError("upstream generate has no language detection")

    def steps(model, audio, slice_s, kwargs):
        yield
        yield
        return SimpleNamespace(
            text="detected", language="fr", segments=[], total_time=0.1
        )

    fam = stt_steps.Family(
        "fake", lambda m: True, lambda m, a, k: True, steps, always=True
    )
    monkeypatch.setattr(stt_steps, "families", lambda: [fam])
    monkeypatch.setenv("YUNSHU_AUX_SLICE_MS", "0")
    eng = _engine(Model())
    out = await eng.transcribe(str(p))
    eng._executor.shutdown(wait=True)
    assert out["text"] == "detected" and out["language"] == "fr"
    assert eng.tasks == 1  # drained inside one engine task
