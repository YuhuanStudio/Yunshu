"""Two clips with the same number of placeholder tokens have identical prompt ids: only the media salt keeps one
clip's prefix checkpoints from serving the other. The real ``OmniEngine`` rows run here on a real ``BatchRunner``
+ round driver + prefix cache over a tiny CPU model; only the processor and the audio tower are stand-ins."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from tests.support.fixed_host import fixed_host

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from mlx_vlm import apc_coordinator  # noqa: E402

from tests.support.driver_runner import driver_runner  # noqa: E402
from tests.support.round_driver_generic_support import (  # noqa: E402, F401
    DEPTH,
    DIM,
    VOCAB,
    TinyLM,
    cpu_and_clear_log,
    prompt,
)
from yunshu_engine import omni_engine  # noqa: E402
from yunshu_engine.apc_manager import YunshuAPCManager  # noqa: E402

AUDIO = VOCAB - 3
N = 700
SPAN = range(40, 600)  # the clip's placeholder tokens


class _Lm(TinyLM):
    """Upstream's ``output_hidden_state_idx`` (the speech tap reads it)."""

    def __call__(self, *args, **kwargs):
        idx = kwargs.pop("output_hidden_state_idx", None)
        out = super().__call__(*args, return_hidden=idx is not None, **kwargs)
        if idx is not None:
            out.hidden_states = out.hidden_states[0]
        return out


def _ids():
    ids = [t if t != AUDIO else 5 for t in prompt(N)]
    for i in SPAN:
        ids[i] = AUDIO
    return ids


def _clip(name):
    mx.random.seed({"a": 1, "b": 2}[name])
    # one strong vector over the whole clip, so the greedy reply depends on which clip was heard
    return mx.broadcast_to(mx.random.normal((1, DIM)) * 12, (len(SPAN), DIM))


class _Checkpoints(apc_coordinator.APCCoordinator):
    """TinyLM's pageable KV normally selects block APC, which the round driver does not use."""

    @property
    def enabled(self):
        return self.manager is not None

    @property
    def is_checkpoint(self):
        return self.enabled


class _Detok:
    def __init__(self):
        self.ids, self.off = [], 0

    def reset(self):
        self.ids, self.off = [], 0

    def add_token(self, t):
        self.ids.append(t)

    def finalize(self):
        pass

    @property
    def last_segment(self):
        text = "".join(f"<{i}>" for i in self.ids)
        seg, self.off = text[self.off :], len(text)
        return seg


@pytest.fixture(autouse=True)
def _fixed_machine(monkeypatch):
    """SPEC-116: the engine is built and loaded here, and the load asks the ledger how much room the host has.
    These tests are about which clip a speech row restores, not the machine's free memory."""
    with fixed_host(monkeypatch):
        yield


def _setup(monkeypatch, *, cached=True):
    """An ``OmniEngine`` whose Thinker rows go through a real runner; returns it and the per-row APC hits."""
    lm = _Lm()
    manager = None
    if cached:
        manager = YunshuAPCManager(
            num_blocks=64,
            block_size=16,
            overrides={"memory_max_gb": 1, "checkpoint_interval_tokens": 256},
        )
        manager._memory_headroom = lambda: 64 << 30
        monkeypatch.setattr(
            manager, "coordinator", lambda model: _Checkpoints(manager, model)
        )
    runner = driver_runner(
        lm, processor=None, apc_manager=manager, apc_semantic_hash=17
    )
    runner.driver._media_ids = {AUDIO}
    runner.stop_tokens = set()
    hits: list[int] = []
    add = runner.driver.add

    def _add(req):
        hits.append(add(req))
        return hits[-1]

    monkeypatch.setattr(runner.driver, "add", _add)

    async def aiter_tokens(ids, **kw):  # the same row, driven inline on this thread
        for t in runner.iter_tokens(ids, **kw):
            yield t
        if runner.driver.apc is not None:
            runner.driver.flush_checkpoints()

    runner.aiter_tokens = aiter_tokens

    class _Embeds:
        def __init__(self, x):
            self.x = x

        def to_dict(self):
            return {"inputs_embeds": self.x}

    def get_input_embeddings(input_ids, input_features=None, **kw):
        e = lm.embed(input_ids)
        e[0, SPAN.start : SPAN.stop] = input_features
        return _Embeds(e)

    def prepare(processor, conv):
        path = next(p["audio"] for p in conv[-1]["content"] if p["type"] == "audio")
        return {
            "input_ids": mx.array([_ids()]),
            "input_features": _clip(path),
        }, None

    from yunshu_engine import omni_talker

    monkeypatch.setattr(omni_talker, "_prepare_inputs", prepare)
    model = SimpleNamespace(
        thinker=SimpleNamespace(get_input_embeddings=get_input_embeddings),
        config=SimpleNamespace(
            im_end_token_id=10**6,
            talker_config=SimpleNamespace(accept_hidden_layer=DEPTH - 1),
            thinker_config=SimpleNamespace(
                audio_token_id=AUDIO, image_token_id=-1, video_token_id=-2
            ),
        ),
    )
    processor = SimpleNamespace(
        tokenizer=SimpleNamespace(detokenizer=_Detok(), all_special_ids=[])
    )
    engine = omni_engine.OmniEngine(
        model=model, processor=processor, runner=runner, suppress_ids=[]
    )
    engine._setup_done = True
    engine._executor = SimpleNamespace(submit=_inline)
    return engine, hits


def _inline(fn, *args):
    from concurrent.futures import Future

    f = Future()
    f.set_result(fn(*args))
    return f


def _transcribe(engine, clip):
    return asyncio.run(engine.transcribe(clip, max_new_tokens=8))


def test_a_transcription_never_restores_another_clips_checkpoint(monkeypatch):
    cold_b = _transcribe(_setup(monkeypatch, cached=False)[0], "b")
    engine, hits = _setup(monkeypatch)
    first_a = _transcribe(engine, "a")
    assert first_a != cold_b, "the stand-in clips must be told apart"
    assert _transcribe(engine, "a") == first_a and hits[-1] > 0, (
        "the same clip must hit, or the next assertion proves nothing"
    )
    got = _transcribe(engine, "b")
    assert hits[-1] == 0, "clip b restored clip a's KV"
    assert got == cold_b


def test_a_speech_row_never_restores_another_clips_checkpoint(monkeypatch):
    """The Thinker row of a spoken turn: the speech tap already kept it off the prefix cache (its hidden rows are
    not cached), and a transcription that left checkpoints behind does not change that."""
    engine, hits = _setup(monkeypatch)

    def speak(engine, clip):
        conv = [{"role": "user", "content": [{"type": "audio", "audio": clip}]}]
        seen: list[int] = []
        real = engine._runner.aiter_tokens

        async def record(ids, **kw):
            assert kw["speech_tap"].positions == list(SPAN)
            async for t in real(ids, **kw):
                seen.append(t)
                yield t

        engine._runner.aiter_tokens = record

        async def run():
            agen = engine._iter_driver(conv, "Ethan", 8)
            async for _kind, _ in agen:
                if len(seen) >= 8:
                    break  # the Talker is not under test
            await agen.aclose()

        try:
            asyncio.run(run())
        finally:
            engine._runner.aiter_tokens = real
        return seen

    cold_b = speak(_setup(monkeypatch, cached=False)[0], "b")
    _transcribe(engine, "a")
    speak(engine, "a")
    assert speak(engine, "b") == cold_b and hits[-1] == 0


def test_a_media_row_without_a_salt_is_refused(monkeypatch):
    """Every producer of prompt inputs must name their salt: a new media path cannot forget it silently."""
    engine, _ = _setup(monkeypatch)
    pkw = {"inputs_embeds": mx.zeros((1, 4, DIM))}
    with pytest.raises(ValueError, match="apc_semantic_hash"):
        engine._runner._new_job([1, 2, 3, 4], max_tokens=1, prompt_kwargs=pkw)
    engine._runner._new_job(
        [1, 2, 3, 4], max_tokens=1, prompt_kwargs=pkw, apc_semantic_hash=3
    )
    engine._runner._new_job([1, 2, 3, 4], max_tokens=1)
