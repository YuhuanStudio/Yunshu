"""SPEC-34: Qwen3-ASR transcription as engine tasks (one per step) instead of one task, same transcript."""

from __future__ import annotations

import asyncio
import threading
import wave
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from yunshu_engine import asr_engine, asr_steps
from yunshu_engine.vad import EnergyVAD


class _Fake:
    """Not a Qwen3ASRModel: ``supported`` must refuse it, so ``generate`` stays the one call."""

    def __init__(self):
        self.calls = 0

    def generate(self, path, **kw):
        self.calls += 1
        return SimpleNamespace(text="plain", language="en", segments=[], total_time=0.1)


class Qwen3ASRModel:  # name matters: supported() checks the class name
    _tokenizer = object()
    _feature_extractor = object()

    def stream_generate(self): ...
    def _preprocess_audio(self): ...
    def get_audio_features(self): ...
    def _build_inputs_embeds(self): ...
    def _build_prompt(self): ...
    def _eos_token_ids(self): ...
    def extract_language(self): ...
    def _language_name(self): ...


class _Wrapper:
    """mlx-audio's ``Model``: forwards attributes to the inner Qwen3ASRModel."""

    def __init__(self):
        self._model = Qwen3ASRModel()

    def __getattr__(self, n):
        return getattr(self._model, n)


def test_supported_qwen3_only_single_path():
    m = _Wrapper()
    assert asr_steps.supported(m, "a.wav", {"temperature": 0.0, "language": "en"})
    assert asr_steps.supported(
        m, "a.wav", {"initial_prompt": "x"}
    )  # upstream drops it too
    assert not asr_steps.supported(m, "a.wav", {"batch_size": 4})
    assert not asr_steps.supported(m, "a.wav", {"stream": True})
    assert not asr_steps.supported(m, "a.wav", {"verbose": True})
    assert not asr_steps.supported(m, "a.wav", {"language": ["en"]})
    assert not asr_steps.supported(m, b"raw", {})
    assert not asr_steps.supported(_Fake(), "a.wav", {})


def test_step_kwargs_keeps_what_upstream_uses():
    kw = {"temperature": 0.2, "initial_prompt": "x", "language": "en", "stream": False}
    assert asr_steps.step_kwargs(kw) == {"temperature": 0.2, "language": "en"}


class _Eng:
    def __init__(self):
        self.tasks = 0

    async def run_on_mlx(self, fn, *args, workspace=0):
        self.tasks += 1
        await asyncio.sleep(0)
        return fn(*args)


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


def _wav(path):
    pcm = np.full(16000, 0.5 * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.tobytes())


@pytest.mark.asyncio
async def test_sliced_qwen3_runs_one_task_per_step_with_the_same_result(
    tmp_path, monkeypatch
):
    p = tmp_path / "a.wav"
    _wav(p)
    model = _Wrapper()
    steps = []

    def fake_steps(inner, path, *, slice_s, **kw):
        steps.append((path, slice_s, kw))
        for _ in range(4):
            yield
        return SimpleNamespace(
            text="steps", language=["en"], segments=[], total_time=0.1
        )

    monkeypatch.setattr(asr_steps, "qwen3_asr_steps", fake_steps)
    monkeypatch.setenv("YUNSHU_AUX_SLICE_MS", "40")
    eng = _engine(model)
    out = await eng.transcribe(str(p), temperature=0.1, language="en")
    eng._executor.shutdown(wait=True)
    assert out["text"] == "steps"
    assert steps and steps[0][1] == 0.04
    assert steps[0][2] == {"temperature": 0.1, "language": "en"}
    assert eng.tasks == 1 + 5  # the generator, four yields and the final advance


@pytest.mark.asyncio
async def test_slice_off_keeps_the_single_generate_call(tmp_path, monkeypatch):
    p = tmp_path / "a.wav"
    _wav(p)
    monkeypatch.setenv("YUNSHU_AUX_SLICE_MS", "0")
    model = _Fake()
    eng = _engine(model)
    out = await eng.transcribe(str(p))
    eng._executor.shutdown(wait=True)
    assert out["text"] == "plain" and model.calls == 1 and eng.tasks == 0


@pytest.mark.asyncio
async def test_sliced_non_qwen3_model_still_calls_generate_once(tmp_path, monkeypatch):
    p = tmp_path / "a.wav"
    _wav(p)
    monkeypatch.setenv("YUNSHU_AUX_SLICE_MS", "40")
    model = _Fake()
    eng = _engine(model)
    out = await eng.transcribe(str(p))
    eng._executor.shutdown(wait=True)
    assert out["text"] == "plain" and model.calls == 1
