"""OpenAI's picture and speech fields, driven by OpenAI's own SDK: each one takes effect or is a 400 that names
it."""

from __future__ import annotations

import base64
import io
import types

import httpx
import openai
import pytest
from fastapi import FastAPI

from yunshu_engine.image_engine import ImageGenEngine
from yunshu_gateway.routers import image_openai, images


def _png(size=(64, 64), mode="RGB", color=(200, 80, 40)) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.new(mode, size, color).save(out, "PNG")
    return out.getvalue()


class Pictures(ImageGenEngine):
    """A picture engine that draws a flat square and records what it was asked."""

    default_steps = 4

    def __init__(self):  # no weights
        self.asked: list[dict] = []

    @property
    def is_loaded(self) -> bool:
        return True

    async def generate_image(self, **kw):
        self.asked.append(kw)
        return _png()

    async def generate(self, **kw):
        self.asked.append(kw)
        return [_png()]

    async def generate_image_stream(self, preview_interval=0, **kw):
        self.asked.append({"preview_interval": preview_interval, **kw})
        for step in (1, 2, 3):
            yield {"step": step, "image": _png(), "is_final": False, "is_preview": True}
        yield {"step": 4, "image": _png(), "is_final": True}


@pytest.fixture
def served(monkeypatch):
    engine = Pictures()
    monkeypatch.setattr(images, "_select_image_engine", lambda *a: engine)
    app = FastAPI()
    app.state.registry = types.SimpleNamespace(
        model_manager=None, get_engine=lambda: engine
    )
    app.include_router(images.router, prefix="/v1")
    client = openai.AsyncOpenAI(
        api_key="x",
        base_url="http://127.0.0.1/v1",
        http_client=httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 1))
        ),
        max_retries=0,
    )
    return client, engine


@pytest.mark.asyncio
async def test_formats_compression_and_quality(served):
    from PIL import Image

    client, engine = served
    for fmt, magic in (("png", b"\x89PNG"), ("jpeg", b"\xff\xd8"), ("webp", b"RIFF")):
        r = await client.images.generate(
            model="m", prompt="p", size="64x64", output_format=fmt
        )
        data = base64.b64decode(r.data[0].b64_json)
        assert data.startswith(magic)
        assert Image.open(io.BytesIO(data)).size == (64, 64)
    await client.images.generate(model="m", prompt="p", size="64x64", quality="high")
    await client.images.generate(model="m", prompt="p", size="64x64", quality="low")
    assert [a["num_inference_steps"] for a in engine.asked[-2:]] == [6, 2]


@pytest.mark.asyncio
async def test_the_sdk_reads_the_stream(served):
    client, _ = served
    stream = await client.images.generate(
        model="m", prompt="p", size="64x64", stream=True, partial_images=2
    )
    seen = [event async for event in stream]
    assert [e.type for e in seen] == [
        "image_generation.partial_image",
        "image_generation.partial_image",
        "image_generation.completed",
    ]
    assert [e.partial_image_index for e in seen[:2]] == [0, 1]
    assert base64.b64decode(seen[-1].b64_json).startswith(b"\x89PNG")
    edit = await client.images.edit(
        model="m",
        prompt="p",
        image=("a.png", _png((100, 50)), "image/png"),
        size="auto",
        stream=True,
        output_format="jpeg",
    )
    events = [event async for event in edit]
    assert [e.type for e in events] == ["image_edit.completed"]
    assert events[0].output_format == "jpeg" and events[0].size == "128x64"


@pytest.mark.parametrize(
    "field",
    [
        {"style": "vivid"},
        {"input_fidelity": "high"},
        {"output_compression": 50},
        {"background": "transparent"},
        {"partial_images": 1},
        {"quality": "ultra"},
        {"moderation": "strict"},
        {"output_format": "gif"},
        {"stream": True, "n": 2},
    ],
)
def test_what_cannot_be_done_is_named(field):
    request = types.SimpleNamespace(
        **{name: None for name in (*image_openai._REFUSED, "moderation")},
        output_format=None,
        output_compression=None,
        background="auto",
        quality=None,
        num_inference_steps=None,
        partial_images=None,
        stream=None,
        n=1,
    )
    for name, value in field.items():
        setattr(request, name, value)
    engine = types.SimpleNamespace(default_steps=4)
    with pytest.raises(Exception) as err:
        image_openai.options(request, engine, "m")
    assert err.value.status_code == 400
    named = next(iter(field)) if "n" not in field else "n"
    assert err.value.detail.startswith(named + ":")


def test_speech_takes_openai_instructions_and_names_one_voice_description():
    from yunshu_gateway.routers.audio import TTSRequest

    assert TTSRequest(model="m", input="x", instructions="calm").instruct == "calm"
    with pytest.raises(ValueError):
        TTSRequest(model="m", input="x", instructions="a", instruct="b")


class Voice:
    """A speech engine that yields two pieces for a segment, as a chunked family does."""

    sample_rate = 24000
    splits_long_text = False
    takes_default_instruct = False

    def text_language(self, *a):
        return None

    async def synthesize_stream(self, **kw):
        from yunshu_engine.audio_wav import audio_to_wav_bytes

        for i in range(2):
            yield {
                "audio": audio_to_wav_bytes([0.1] * 4800, 24000)
                if i == 0
                else b"\x10\x00" * 4800
            }
        yield {"is_final": True, "audio": b""}


@pytest.mark.asyncio
@pytest.mark.parametrize("fmt", ["pcm", "wav", "mp3", "opus", "aac", "flac"])
async def test_speech_sse_sends_each_piece_as_it_comes(fmt):
    import json

    from yunshu_gateway.routers.audio import TTSRequest, _speech_events

    class Client:
        async def is_disconnected(self):
            return False

    req = TTSRequest(model="m", input="x", response_format=fmt, stream_format="sse")
    events = [
        json.loads(e.split("data: ", 1)[1])
        async for e in _speech_events(Voice(), req, Client())
        if "data: " in e
    ]
    assert events[-1] == {"type": "speech.audio.done"}
    data = [base64.b64decode(e["audio"]) for e in events[:-1]]
    assert all(e["type"] == "speech.audio.delta" for e in events[:-1]) and data
    if fmt == "pcm":
        assert [len(d) for d in data] == [9600, 9600]
    else:
        if fmt == "wav":
            import wave

            from yunshu_gateway.routers.audio import _wav_truncation

            assert _wav_truncation(b"".join(data)) is None  # our own upload check

            with wave.open(io.BytesIO(b"".join(data))) as w:  # obeys the header
                assert len(w.readframes(w.getnframes())) == 19200
        import av

        with av.open(io.BytesIO(b"".join(data))) as container:
            samples = sum(f.samples for f in container.decode(audio=0))
        assert samples >= 9600


def test_rerank_cuts_documents_and_joins_fields():
    from yunshu_gateway.routers.scoring import RerankRequest, _cut_tokens

    class Words:
        def encode(self, text, add_special_tokens=False):
            return text.split()

        def decode(self, ids):
            return " ".join(ids)

    engine = types.SimpleNamespace(_tokenizer=Words())
    assert _cut_tokens(engine, ["a b c d", {"image": "x"}], 2) == [
        "a b",
        {"image": "x"},
    ]
    ok = RerankRequest(
        model="m",
        query="q",
        documents=[{"title": "t", "body": "b"}],
        rank_fields=["title", "body"],
        priority=3,
    )
    assert ok.priority == 3
    with pytest.raises(ValueError):
        RerankRequest(
            model="m", query="q", documents=[{"title": "t"}], rank_fields=["x"]
        )


class Guided(Pictures):
    supports_guidance = True
    supports_negative_prompt = True


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["generations", "edits"])
async def test_streamed_and_plain_ask_the_engine_the_same(served, monkeypatch, route):
    client, _ = served
    engine = Guided()
    monkeypatch.setattr(images, "_select_image_engine", lambda *a: engine)
    extra = {"seed": 5, "negative_prompt": "fog", "guidance_scale": 4.0}
    common = dict(model="m", prompt="p", size="64x64", extra_body=extra)
    if route == "edits":
        common["image"] = ("i.png", _png(), "image/png")
    call = getattr(client.images, "generate" if route == "generations" else "edit")
    await call(**common)
    [e async for e in await call(**common, stream=True)]
    plain, streamed = [
        {
            k: v
            for k, v in asked.items()
            if k not in ("cancel_event", "preview_interval")
        }
        for asked in engine.asked
    ]
    assert plain == streamed
    assert plain["negative_prompt"] == "fog" and plain["guidance_scale"] == 4.0


@pytest.mark.asyncio
async def test_a_slow_conversion_does_not_stop_a_neighbours_stream(served, monkeypatch):
    import asyncio
    import time

    client, _ = served

    def slow(png, opts):
        time.sleep(0.5)  # a large picture to webp
        return png

    monkeypatch.setattr(image_openai, "encode", slow)
    gaps: list[float] = []

    async def neighbour():
        last = time.monotonic()
        while True:
            await asyncio.sleep(0.01)
            gaps.append(time.monotonic() - last)
            last = time.monotonic()

    ticking = asyncio.create_task(neighbour())
    try:
        common = dict(model="m", prompt="p", size="64x64", output_format="webp")
        await client.images.generate(**common)
        [e async for e in await client.images.generate(**common, stream=True)]
    finally:
        ticking.cancel()
    assert max(gaps) < 0.3, max(gaps)
