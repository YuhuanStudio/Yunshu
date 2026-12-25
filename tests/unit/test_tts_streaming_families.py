"""Audio leaves while the model generates (B-081), and an interrupted synthesis takes no further step (B-156)."""

import asyncio
import time
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from yunshu_engine.serving.one_at_a_time import OneAtATime
from yunshu_engine.tts_engine import TTSEngine
from yunshu_engine.tts_language import first_sentence_apart


class _Model:
    sample_rate = 24000

    def __init__(self, model_type):
        self.config = types.SimpleNamespace(model_type=model_type)
        self.asked: dict = {}
        self.steps = 0

    def generate(
        self, text, verbose=False, stream=False, streaming_interval=2.0, voice=None
    ):
        self.asked = {"text": text, "stream": stream, "interval": streaming_interval}
        for _ in range(100):
            self.steps += 1
            yield types.SimpleNamespace(audio=np.zeros(240), text="")


def _engine(model):
    engine = TTSEngine.__new__(TTSEngine)
    engine.__init__("/nonexistent")
    engine._model = model
    engine._executor = ThreadPoolExecutor(max_workers=1)
    return engine


def _first_chunks(engine, cancel=None, take=1):
    async def run():
        got = 0
        async for chunk in engine.synthesize_stream(
            "Hello there. And the rest of it.", cancel_event=cancel
        ):
            if chunk["audio"]:
                got += 1
                if got == take and cancel is not None:
                    cancel.set()
        return got

    return asyncio.run(run())


@pytest.mark.parametrize("interval, asked", [("", True), ("0", False)])
def test_qwen3_tts_is_asked_to_stream(monkeypatch, interval, asked):
    if interval:
        monkeypatch.setenv("YUNSHU_TTS_STREAM_INTERVAL", interval)
    model = _Model("qwen3_tts")
    _first_chunks(_engine(model))
    assert model.asked["stream"] is asked
    assert model.asked["interval"] == (0.32 if asked else 2.0)


def test_an_interrupt_takes_no_step_after_the_running_one():
    model = _Model("something")
    engine = _engine(model)

    async def run():
        cancel = asyncio.Event()
        async for _chunk in engine.synthesize_stream("Hello.", cancel_event=cancel):
            cancel.set()

    asyncio.run(run())
    engine._executor.shutdown(wait=True)
    assert model.steps == 1


@pytest.mark.parametrize(
    "text, parts",
    [
        ("Hello there. And more. And more.", ["Hello there.", "And more. And more."]),
        ("今天是星期四。请带上报告。再见。", ["今天是星期四。", "请带上报告。再见。"]),
        ("Ask Dr. Smith about it tomorrow", ["Ask Dr. Smith about it tomorrow"]),
        ("Pi is 3.14 and that is that", ["Pi is 3.14 and that is that"]),
    ],
)
def test_the_first_sentence_is_a_segment_of_its_own(text, parts):
    assert first_sentence_apart(text).split("\n") == parts


def test_orpheus_is_asked_to_stream_whatever_its_config_calls_it():
    class Orpheus(_Model):
        pass

    Orpheus.__module__ = "mlx_audio.tts.models.llama.llama"
    model = Orpheus("something_else")
    _first_chunks(_engine(model))
    assert model.asked["stream"] is True


def test_csm_streams_one_request_at_a_time():
    class Sesame(_Model):
        pass

    Sesame.__module__ = "mlx_audio.tts.models.sesame.sesame"
    model = Sesame("csm")
    engine = _engine(model)
    _first_chunks(engine)
    assert model.asked["stream"] is True
    assert isinstance(engine._one_at_a_time(), OneAtATime)


class _Codec:
    """A decoder that remembers what it heard since its last reset."""

    def __init__(self):
        self.heard = 0

    def reset(self):
        self.heard = 0


@pytest.mark.parametrize("streamed", [False, True])
def test_one_request_never_decodes_into_the_next(streamed):
    class Csm(_Model):
        _streaming_decoder = _Codec()

        def generate(self, text, verbose=False, stream=False, streaming_interval=0.5):
            self.before = self._streaming_decoder.heard
            self._streaming_decoder.heard += 1
            yield types.SimpleNamespace(audio=np.zeros(240), text="")

    model = Csm("csm")
    engine = _engine(model)

    async def run():
        seen = []
        for _ in range(2):
            if streamed:
                async for _chunk in engine.synthesize_stream("Hello."):
                    pass
            else:
                await engine.synthesize("Hello.")
            seen.append(model.before)
        return seen

    assert asyncio.run(run()) == [0, 0]


def test_a_forced_stream_generate_is_not_used_where_generate_can_stream():
    class Orpheus(_Model):
        def stream_generate(self, text, **kwargs):
            raise AssertionError("streams whatever was asked")

    _first_chunks(_engine(Orpheus("llama")))


@pytest.mark.parametrize("kind", ["qwen3_tts", "llama", "sesame", "fish_drama3"])
def test_a_resampled_speed_is_not_streamed_in_chunks(kind):
    model = _Model(kind)

    async def run():
        async for _chunk in _engine(model).synthesize_stream("Hello.", speed=1.25):
            pass

    asyncio.run(run())
    assert model.asked["stream"] is False


@pytest.mark.parametrize(
    "setting, stream, interval",
    [("", True, 0.32), ("0", False, 2.0), ("0.001", True, 0.08)],
)
def test_one_interval_rule_for_every_streaming_engine(
    monkeypatch, setting, stream, interval
):
    if setting:
        monkeypatch.setenv("YUNSHU_TTS_STREAM_INTERVAL", setting)
    for kind in ("fish_drama3", "llama"):
        model = _Model(kind)
        _first_chunks(_engine(model))
        assert (model.asked["stream"], model.asked["interval"]) == (stream, interval)


class _Slow(_Model):
    def generate(
        self, text, verbose=False, stream=False, streaming_interval=2.0, voice=None
    ):
        self.asked = {"stream": stream}
        for _ in range(1 if stream else 40):
            time.sleep(0.01)
            yield types.SimpleNamespace(audio=np.zeros(240), text="")


@pytest.mark.parametrize("kind, waits", [("qwen3_tts", False), ("sesame", True)])
def test_a_long_plain_request_blocks_streaming_only_where_state_is_shared(kind, waits):
    engine = _engine(_Slow(kind))

    async def run():
        plain = asyncio.create_task(engine.synthesize("A long text."))
        await asyncio.sleep(0.05)
        async for _chunk in engine.synthesize_stream("Now."):
            break
        had_to_wait = plain.done()
        await plain
        return had_to_wait

    assert asyncio.run(run()) is waits


def test_csm_resets_between_paragraphs_of_a_plain_request_too():
    model = _Model("sesame")
    asyncio.run(_engine(model).synthesize("One.\nTwo."))
    assert model.asked["stream"] is True


def test_no_first_sentence_ends_at_an_abbreviation():
    text = "It takes approx. ten minutes. Then we go."
    assert first_sentence_apart(text).split("\n") == [
        "It takes approx. ten minutes.",
        "Then we go.",
    ]
