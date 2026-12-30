"""Chat audio uses the shared turn, with matching text, formats, usage and refusal."""

import base64
import contextlib
import io
import json
import wave
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from yunshu_gateway.routers import omni
from yunshu_gateway.spoken_chat import pcm16, spoken_chat
from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest


class Speaker:
    sample_rate = 24000
    valid_speakers = {"en", "zh"}

    def __init__(self):
        self.calls = []
        self.cancel = None
        self.sound = np.array([0.2, -0.3, 0.1], dtype=np.float32)

    async def aload(self):
        pass

    def resolve_speaker(self, voice):
        return (voice or "zh") if voice in (None, "zh", "en") else None

    async def stream(self, *args, **kwargs):
        self.calls.append(kwargs)
        self.cancel = kwargs["cancel"]
        yield SimpleNamespace(kind="text", data="臺灣 `code()` ")
        yield SimpleNamespace(kind="audio", data=self.sound)
        yield SimpleNamespace(kind="text", data="is beautiful.")
        yield SimpleNamespace(
            kind="done",
            data=dict(
                finish_reason="stop",
                usage=dict(
                    prompt_tokens=7,
                    completion_tokens=4,
                    total_tokens=11,
                ),
            ),
        )


def client(monkeypatch, speaker):
    monkeypatch.setattr(omni, "_get_omni_engine", lambda *a, **kw: speaker)
    app = FastAPI()
    app.state.registry = object()

    @app.post("/chat")
    async def chat(req: ChatCompletionRequest, request: Request):
        return await spoken_chat(
            req,
            request,
            object(),
            [m.model_dump() for m in req.messages],
            "chatcmpl-test",
        )

    return TestClient(app)


def body(**kw):
    return {
        "model": "tiny",
        "messages": [{"role": "user", "content": "hello"}],
        "modalities": ["text", "audio"],
        **kw,
    }


def test_complete_wav_has_written_transcript_usage_and_cancellation(monkeypatch):
    speaker = Speaker()
    result = (
        client(monkeypatch, speaker)
        .post("/chat", json=body(audio={"voice": "zh", "format": "wav"}))
        .json()
    )
    message = result["choices"][0]["message"]
    assert (
        message["content"]
        == message["audio"]["transcript"]
        == "臺灣 `code()` is beautiful."
    )
    with wave.open(io.BytesIO(base64.b64decode(message["audio"]["data"]))) as wav:
        assert wav.getframerate() == 24000 and wav.getsampwidth() == 2
        assert wav.readframes(3) == pcm16(speaker.sound)
    assert result["usage"] == dict(
        prompt_tokens=7, completion_tokens=4, total_tokens=11
    )
    assert speaker.cancel.is_set()


def test_streaming_pcm_and_written_text_are_interleaved_and_usage_is_last(monkeypatch):
    speaker = Speaker()
    response = client(monkeypatch, speaker).post(
        "/chat",
        json=body(
            stream=True,
            stream_options={"include_usage": True},
            audio={"voice": "en", "format": "pcm16"},
            repetition_penalty=1.1,
            seed=13,
            cache_salt="private",
        ),
        headers={"x-yunshu-cache-store": "off"},
    )
    records = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    deltas = [r["choices"][0]["delta"] for r in records if r["choices"]]
    assert deltas[1]["content"] == "臺灣 `code()` "
    assert base64.b64decode(deltas[2]["audio"]["data"]) == pcm16(speaker.sound)
    assert (
        records[-1]["choices"] == [] and records[-1]["usage"]["completion_tokens"] == 4
    )
    assert speaker.calls[0]["cache_store"] is False
    assert speaker.calls[0]["sampling"]["repetition_penalty"] == 1.1
    assert speaker.calls[0]["sampling"]["cache_salt"] == "private"
    assert speaker.cancel.is_set() and response.text.endswith("data: [DONE]\n\n")


@pytest.mark.parametrize(
    "extra,match",
    [
        ({"stream": True, "audio": {"format": "wav"}}, "pcm16"),
        ({"audio": {"voice": "unknown"}}, "Unknown voice"),
        ({"stop": ["end"]}, "stop"),
        ({"prompt_cache_options": {"mode": "explicit"}}, "prompt_cache_options"),
    ],
)
def test_unsupported_audio_options_refuse_before_a_turn(monkeypatch, extra, match):
    speaker = Speaker()
    response = client(monkeypatch, speaker).post("/chat", json=body(**extra))
    assert response.status_code == 400 and match in response.text
    assert speaker.calls == []


def test_missing_voice_files_is_a_clear_http_refusal(monkeypatch):
    speaker = Speaker()

    async def missing():
        raise ValueError(
            "Native speech assets are missing: run scripts/convert_minicpm_voice.py"
        )

    speaker.aload = missing
    response = client(monkeypatch, speaker).post("/chat", json=body())
    assert response.status_code == 400 and "convert_minicpm_voice.py" in response.text


@pytest.mark.asyncio
async def test_a_gone_stream_unregisters_cancel_and_closes_the_turn(monkeypatch):
    from yunshu_engine.request_tracker import get_request_tracker

    speaker = Speaker()
    monkeypatch.setattr(omni, "_get_omni_engine", lambda *a, **kw: speaker)
    req = ChatCompletionRequest(**body(stream=True))
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(registry=None)), headers={}
    )

    async def disconnected():
        return False

    request.is_disconnected = disconnected
    response = await spoken_chat(req, request, object(), [], "chatcmpl-disconnect")
    async with contextlib.aclosing(response.body_iterator) as stream:
        await anext(stream)  # role
        await anext(stream)  # first text: the turn is now running
    assert speaker.cancel.is_set()
    assert get_request_tracker().get("chatcmpl-disconnect") is None


def test_public_chat_route_keeps_the_release_gate_and_dispatches_qualified_audio(
    monkeypatch,
):
    from tests.support.engine_stub import loaded_engine
    from tests.support.gateway_registry import set_engine
    from yunshu_engine.arch.formats import senses
    from yunshu_engine.model_card import ModelCard
    from yunshu_gateway import model_cards
    from yunshu_gateway.main import create_app

    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    speaker = Speaker()
    engine = loaded_engine("tiny-spoken")
    engine._config = {
        "model_type": "minicpmo5_5",
        "tts_config": {"hidden_size": 8},
        "text_config": {"model_type": "qwen3_5_moe_text", "hidden_size": 8},
    }

    def card(*args):
        have = senses.of(engine._config)
        return ModelCard(
            id="tiny-spoken",
            display_name="tiny",
            kind="omni",
            family="minicpmo5_5",
            input_modalities=list(have.served_inputs),
            output_modalities=list(have.served_outputs),
        )

    monkeypatch.setattr(model_cards, "find_card", card)
    monkeypatch.setattr(omni, "_get_omni_engine", lambda *a, **kw: speaker)
    set_engine(engine)
    try:
        http = TestClient(create_app())
        payload = body(model="tiny-spoken", audio={"voice": "en", "format": "wav"})
        withheld = http.post("/v1/chat/completions", json=payload)
        assert withheld.status_code == 400 and "audio output" in withheld.text
        assert speaker.calls == []
        # Qualification is local to this test, exactly as the lead's isolated harness.
        monkeypatch.setattr(
            senses, "_VOICE_SERVED", (*senses._VOICE_SERVED, "tts_config")
        )
        spoken = http.post("/v1/chat/completions", json=payload)
        assert spoken.status_code == 200, spoken.text
        assert (
            spoken.json()["choices"][0]["message"]["audio"]["transcript"]
            == "臺灣 `code()` is beautiful."
        )
        assert len(speaker.calls) == 1
    finally:
        set_engine(None)


def test_a_voice_that_fails_midway_ends_with_an_error_event_and_a_log_line(
    monkeypatch, caplog
):
    class Broken(Speaker):
        async def stream(self, *args, **kwargs):
            yield SimpleNamespace(kind="text", data="Hello ")
            raise RuntimeError("the vocoder broke")

    response = client(monkeypatch, Broken()).post(
        "/chat", json=body(stream=True, audio={"format": "pcm16"})
    )
    events = [e for e in response.text.split("\n\n") if e]
    assert events[-1] == "data: [DONE]"
    assert "error" in json.loads(events[-2][6:])
    assert "the vocoder broke" in caplog.text


def test_every_sampling_word_the_route_sends_is_one_the_runner_takes():
    """The first real reply died here: ``repetition_penalty`` went to the runner as it came."""
    import inspect

    from yunshu_engine.batch_runner import BatchRunner
    from yunshu_engine.omni_engine import OmniEngine

    engine = OmniEngine.__new__(OmniEngine)
    engine._suppress_ids = []
    options = engine._row_options(
        dict(
            temperature=0.7,
            top_p=0.9,
            top_k=20,
            min_p=0.05,
            seed=3,
            repetition_penalty=1.1,
            frequency_penalty=0.2,
            presence_penalty=0.3,
            logit_bias={"5": -100},
            cache_salt="s",
        )
    )
    assert set(options) <= set(inspect.signature(BatchRunner._new_job).parameters)
    assert len(options["logits_processors"]) == 3
    assert engine._row_options(None) == {"temperature": 0.0, "logits_processors": None}
