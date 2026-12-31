"""The real session dispatcher and receive loop with a native live-row transport."""

from __future__ import annotations

import asyncio
import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import WebSocketDisconnect
from PIL import Image

from yunshu_engine.round_driver.duplex import DuplexRow
from yunshu_gateway.realtime import duplex, wire_ga
from yunshu_gateway.realtime.session import RealtimeSession


class Socket:
    def __init__(self):
        self.sent = []
        self.inbox = asyncio.Queue()
        self.closed = False

    async def send_json(self, event):
        self.sent.append(event)

    async def receive_text(self):
        message = await self.inbox.get()
        if isinstance(message, BaseException):
            raise message
        return message

    async def close(self):
        self.closed = True


class Engine:
    is_running = True

    def __init__(self):
        self.row = DuplexRow(lambda: None, lambda: None)
        self.row.initialized = True
        self.options = []

    def can_duplex(self):
        return True

    def duplex_voices(self):
        return ["alloy", "zh", "en"]

    def context_limit(self):  # a method, as on the served engine
        return 0

    async def open_duplex(self, **kwargs):
        self.options.append(kwargs)
        return self.row


@pytest.fixture
def session(monkeypatch):
    socket, engine = Socket(), Engine()
    s = RealtimeSession(socket, SimpleNamespace(model_manager=None))
    monkeypatch.setattr(s, "_resolve_engine", lambda: engine)

    async def close_engine(engine, row):
        row.close()

    monkeypatch.setattr(duplex, "close_session", close_engine)
    duplex.configure(s)
    return s, engine, socket


async def until(predicate):
    async def run():
        while not predicate():
            await asyncio.sleep(0.001)

    await asyncio.wait_for(run(), 3)


def step(text="臺灣", end=False):
    return SimpleNamespace(text=text, turn_start=True, turn_end=end)


def test_the_live_context_is_capped_and_an_unknown_length_is_the_cap(session):
    s, engine, _ = session
    assert s.session.duplex_context_tokens == 32768
    engine.context_limit = lambda: 4096
    duplex.configure(s)
    assert s.session.duplex_context_tokens == 4096


@pytest.mark.asyncio
async def test_duplex_uses_one_second_pcm_without_vad_asr_or_tts(session, monkeypatch):
    s, engine, socket = session

    async def forbidden(*args, **kwargs):
        pytest.fail("Duplex must not enter the cascade")

    monkeypatch.setattr(s, "_run_vad", forbidden)
    monkeypatch.setattr(s, "_start_asr_load", forbidden)
    await s._handle_event(
        {
            "type": "session.update",
            "session": {
                "instructions": "請用繁體中文回答",
                "tools": [
                    {
                        "type": "function",
                        "name": "clock",
                        "parameters": {"type": "object"},
                    }
                ],
            },
        }
    )
    await s._handle_event(
        {
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(b"\0" * 24000).decode(),
        }
    )
    assert not engine.row.inputs
    await s._handle_event(
        {
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(b"\0" * 24000).decode(),
        }
    )
    assert len(engine.row.inputs) == 1
    assert engine.row.inputs[0][0].shape == (16000,)
    assert s._audio_buffer == b""
    assert engine.options[0]["instructions"] == "請用繁體中文回答"
    assert engine.options[0]["tools"][0]["function"]["name"] == "clock"
    assert (
        s.session.turn_detection is None and s.session.input_audio_transcription is None
    )
    ga = wire_ga.to_ga(socket.sent[0])[0]
    assert ga["session"]["audio"]["input"]["format"]["rate"] == 24000
    assert ga["session"]["audio"]["output"]["format"]["rate"] == 24000
    await s._duplex.close()


@pytest.mark.asyncio
async def test_audio_then_transcript_tools_while_talking_and_next_second_result(
    session,
):
    s, engine, socket = session
    await s._handle_event({"type": "response.create"})
    engine.row.emit(("speech", step(), np.zeros(24000, np.float32)))
    await until(
        lambda: any(e["type"] == "response.audio_transcript.delta" for e in socket.sent)
    )
    engine.row.emit(
        (
            "tool",
            SimpleNamespace(id="call_1", name="clock", arguments={}, error=""),
            None,
        )
    )
    await until(
        lambda: any(
            e["type"] == "response.function_call_arguments.done" for e in socket.sent
        )
    )
    assert not any(e["type"] == "response.done" for e in socket.sent)
    await s._handle_event(
        {
            "type": "conversation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "現在三點",
            },
        }
    )
    assert list(engine.row.results) == [("tool_result", ("call_1", "現在三點"))]
    engine.row.emit(("speech", step("再見", end=True), np.zeros(24000, np.float32)))
    await until(lambda: any(e["type"] == "response.done" for e in socket.sent))
    kinds = [e["type"] for e in socket.sent]
    assert kinds.index("response.audio.delta") < kinds.index(
        "response.audio_transcript.delta"
    )
    done = next(e for e in socket.sent if e["type"] == "response.done")
    assert done["response"]["status"] == "completed"
    assert done["response"]["output"][0]["content"][0]["transcript"] == "臺灣再見"
    assert done["response"]["output"][1]["type"] == "function_call"
    await s._duplex.close()


@pytest.mark.asyncio
async def test_cancel_drops_queued_audio_and_truncate_claims_only_complete_chunks(
    session,
):
    s, engine, socket = session
    await s._handle_event({"type": "response.create"})
    engine.row.emit(("speech", step("第一秒"), np.zeros(24000, np.float32)))
    await until(
        lambda: any(e["type"] == "response.audio_transcript.delta" for e in socket.sent)
    )
    item = s._duplex.item
    engine.row.emit(("speech", step("尚未送出"), np.zeros(24000, np.float32)))
    await s._handle_event({"type": "response.cancel"})
    assert engine.row.interrupted.is_set()
    assert all(e.get("delta") != "尚未送出" for e in socket.sent)
    done = [e for e in socket.sent if e["type"] == "response.done"]
    assert len(done) == 1 and done[0]["response"]["status"] == "cancelled"
    await s._handle_event(
        {
            "type": "conversation.item.truncate",
            "item_id": item.item_id,
            "content_index": 0,
            "audio_end_ms": 500,
        }
    )
    assert item.content[0]["transcript"] == ""
    assert socket.sent[-1]["x_yunshu_transcript_alignment"] == "complete_audio_chunks"
    await s._duplex.close()


@pytest.mark.asyncio
async def test_picture_item_and_buffer_clear_have_a_bounded_next_second(session):
    s, engine, socket = session
    out = io.BytesIO()
    Image.new("RGB", (32, 32)).save(out, format="PNG")
    image = "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()
    event = {
        "type": "conversation.item.create",
        "item": {
            "id": "frame_1",
            "type": "message",
            "role": "user",
            "content": [{"type": "input_image", "image_url": image}],
        },
    }
    await s._handle_event(event)
    await s._handle_event({**event, "item": {**event["item"], "id": "frame_2"}})
    assert socket.sent[-1]["type"] == "error"
    await s._handle_event(
        {
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(b"\0" * 48000).decode(),
        }
    )
    assert engine.row.inputs[0][1].size == (32, 32)
    assert s._duplex.picture is None
    await s._handle_event({"type": "input_audio_buffer.clear"})
    assert socket.sent[-1]["type"] == "input_audio_buffer.cleared"
    await s._duplex.close()


@pytest.mark.asyncio
async def test_real_receive_loop_releases_vanished_client(session):
    import json

    s, engine, socket = session
    task = asyncio.create_task(s.run())
    await socket.inbox.put(json.dumps({"type": "response.create"}))
    await until(lambda: bool(engine.options))
    await socket.inbox.put(WebSocketDisconnect())
    await asyncio.wait_for(task, 3)
    assert engine.row.closed and engine.row.nbytes == 0
    assert socket.closed


@pytest.mark.asyncio
async def test_send_failure_and_pressure_are_terminal_and_visible(session):
    s, engine, socket = session
    await s._handle_event({"type": "response.create"})
    engine.row.close("memory pressure")
    await until(lambda: any(e["type"] == "error" for e in socket.sent))
    assert socket.sent[-1]["error"]["code"] == "duplex_ended"
    assert "memory pressure" in socket.sent[-1]["error"]["message"]
    await s._duplex.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "update",
    [
        {"modalities": ["text"]},
        {"output_audio_format": "g711_ulaw"},
        {"tool_choice": "required"},
    ],
)
async def test_invalid_configuration_is_atomic(session, update):
    s, engine, socket = session
    await s._handle_event({"type": "session.update", "session": update})
    assert socket.sent[-1]["type"] == "error"
    assert s.session.turn_detection is None and s.session.input_audio_format == "pcm16"
    assert not engine.options
    await s._duplex.close()


@pytest.mark.asyncio
async def test_ga_accepts_local_voice_and_rejects_the_wrong_sample_rate(session):
    s, engine, socket = session
    s.dialect = "ga"
    await s._handle_event(
        {
            "type": "session.update",
            "session": {
                "audio": {"input": {"format": {"type": "audio/pcm", "rate": 22050}}}
            },
        }
    )
    assert socket.sent[-1]["type"] == "error" and not engine.options
    await s._handle_event(
        {
            "type": "session.update",
            "session": {
                "audio": {
                    "input": {"format": {"type": "audio/pcm", "rate": 16000}},
                    "output": {"voice": "zh"},
                }
            },
        }
    )
    assert socket.sent[-1]["type"] == "session.updated"
    assert s.session.voice == "zh"
    await s._duplex.close()


@pytest.mark.asyncio
async def test_cancel_discards_a_dequeued_second_but_keeps_tool_calls(session):
    s, engine, socket = session
    await s._handle_event({"type": "response.create"})
    await s._duplex.send_lock.acquire()
    engine.row.emit(("speech", step("尚未送出"), np.zeros(24000, np.float32)))
    await until(engine.row.output.empty)
    call = SimpleNamespace(id="call_1", name="clock", arguments={}, error="")
    engine.row.emit(("tool", call, None))
    cancel = asyncio.create_task(s._duplex.cancel())
    await until(engine.row.interrupted.is_set)
    s._duplex.send_lock.release()
    await cancel
    await until(lambda: "call_1" in s._duplex.pending_calls)
    assert not any(e["type"] == "response.audio.delta" for e in socket.sent)
    assert any(
        e["type"] == "response.function_call_arguments.done" for e in socket.sent
    )
    await s._duplex.close()


@pytest.mark.asyncio
async def test_a_send_failure_releases_the_live_row(session, monkeypatch):
    s, engine, socket = session
    await s._handle_event({"type": "response.create"})

    async def vanished(event):
        raise WebSocketDisconnect()

    monkeypatch.setattr(socket, "send_json", vanished)
    engine.row.emit(("speech", step(), np.zeros(24000, np.float32)))
    await asyncio.wait_for(s._duplex.task, 3)
    assert engine.row.closed and s._duplex.closed
    await s._duplex.close()


@pytest.mark.asyncio
async def test_failed_open_releases_its_quota_before_retry(session, monkeypatch):
    from yunshu_gateway.security import key_store

    s, engine, socket = session
    s._key_id = "test"
    releases = []
    monkeypatch.setattr(
        key_store, "get_store", lambda: SimpleNamespace(release=releases.append)
    )

    async def admitted():
        return True

    async def failed(**kwargs):
        raise ValueError("insufficient memory")

    monkeypatch.setattr(s, "_admit_key", admitted)
    monkeypatch.setattr(engine, "open_duplex", failed)
    for _ in range(2):
        await s._handle_event({"type": "response.create"})
        assert socket.sent[-1]["type"] == "error"
    assert releases == ["test", "test"]
    assert not s._duplex.admitted
    await s._duplex.close()


@pytest.mark.asyncio
async def test_truncate_rejects_a_picture_and_duplicate_item_does_not_queue_it(session):
    s, engine, socket = session
    from yunshu_gateway.realtime.conversation import ConversationItem

    s.conversation.add_item(
        ConversationItem(
            "exists",
            "message",
            "user",
            [{"type": "input_image", "image_url": "unused"}],
        )
    )
    await s._handle_event(
        {"type": "conversation.item.truncate", "item_id": "exists", "audio_end_ms": 0}
    )
    assert socket.sent[-1]["type"] == "error"
    await s._handle_event(
        {
            "type": "conversation.item.create",
            "item": {
                "id": "exists",
                "type": "message",
                "role": "user",
                "content": [{"type": "input_image", "image_url": "unused"}],
            },
        }
    )
    assert socket.sent[-1]["type"] == "error" and s._duplex.picture is None
    await s._duplex.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event",
    [
        {"type": "session.update", "session": {"modalities": ["text"]}},
        {"type": "session.update", "session": {"type": "transcription"}},
        {"type": "transcription_session.update"},
        {"type": "conversation.item.delete", "item_id": "unknown"},
    ],
)
async def test_duplex_refuses_cascade_or_unapplied_options(session, event):
    s, engine, socket = session
    await s._handle_event(event)
    assert socket.sent[-1]["type"] == "error"
    assert not engine.options and s.session.modalities == ["audio"]
    if hasattr(s, "_duplex"):
        await s._duplex.close()


@pytest.mark.asyncio
async def test_rejected_audio_append_is_atomic(session):
    s, engine, socket = session
    audio = base64.b64encode(b"\0" * 48000).decode()  # a second at 24 kHz
    for _ in range(2):
        await s._handle_event({"type": "input_audio_buffer.append", "audio": audio})
    await s._handle_event({"type": "input_audio_buffer.append", "audio": audio})
    assert socket.sent[-1]["type"] == "error"
    assert len(engine.row.inputs) == 2 and not s._duplex.pcm
    engine.row.inputs.popleft()
    await s._handle_event({"type": "input_audio_buffer.append", "audio": audio})
    assert len(engine.row.inputs) == 2 and not s._duplex.pcm
    await s._duplex.close()


@pytest.mark.asyncio
async def test_blocked_socket_times_out_and_releases_row(session, monkeypatch):
    s, engine, socket = session
    await s._handle_event({"type": "response.create"})

    async def blocked(event):
        await asyncio.Future()

    monkeypatch.setattr(socket, "send_json", blocked)
    monkeypatch.setattr(duplex, "SEND_TIMEOUT_S", 0.5)
    engine.row.emit(("speech", step(), np.zeros(24000, np.float32)))
    # One timed-out data write followed by the attempted terminal notification.
    await asyncio.wait_for(s._duplex.task, 5)
    assert s._duplex.closed and engine.row.closed
    await s._duplex.close()


@pytest.mark.asyncio
async def test_the_listen_speak_threshold_changes_during_the_talk(session):
    s, engine, socket = session
    await s._handle_event(
        {"type": "session.update", "session": {"x_yunshu_speak_threshold": 0.6}}
    )
    assert engine.row.speak_threshold is None  # no row yet: set when it opens
    await s._handle_event({"type": "response.create"})
    assert engine.row.speak_threshold == 0.6
    await s._handle_event(
        {"type": "session.update", "session": {"x_yunshu_speak_threshold": 1}}
    )
    assert engine.row.speak_threshold == 1.0
    assert socket.sent[-1]["session"]["x_yunshu_duplex"]["speak_threshold"] == 1.0
    await s._handle_event(
        {"type": "session.update", "session": {"x_yunshu_speak_threshold": 2}}
    )
    assert socket.sent[-1]["type"] == "error" and engine.row.speak_threshold == 1.0
    await s._duplex.close()


def test_the_row_gives_the_threshold_to_the_model_before_the_next_second():
    given = []

    class Backend:
        def set_speak_threshold(self, value):
            given.append(value)

        def second(self, sound, picture, emit):
            yield

    row = DuplexRow(lambda: None, lambda: None)
    row.backend, row.initialized, row.speak_threshold = Backend(), True, 0.9
    row.append(None)
    row.advance()
    assert given == [0.9]


def tone(rate, seconds=1.0):
    wave = np.sin(2 * np.pi * 440 * np.arange(int(rate * seconds)) / rate)
    return (wave * 8000).astype("<i2").tobytes()


def pitch(heard):
    spectrum = np.abs(np.fft.rfft(heard))
    return np.argmax(spectrum) * 16000 / heard.size


@pytest.mark.parametrize("dialect", ["beta", "ga"])
@pytest.mark.asyncio
async def test_an_openai_client_is_heard_at_its_24_khz(session, dialect):
    s, engine, _ = session
    s.dialect = dialect
    sent = tone(24000)
    for at in range(0, len(sent), 4800):  # 100 ms pieces, as a client sends them
        audio = base64.b64encode(sent[at : at + 4800]).decode()
        await s._handle_event({"type": "input_audio_buffer.append", "audio": audio})
    [(sound, _)] = engine.row.inputs
    assert sound.shape == (16000,) and abs(pitch(sound) - 440) < 2
    await s._duplex.close()


@pytest.mark.parametrize(
    "fmt, rate",
    [
        ({"type": "audio/pcm", "rate": 48000}, 48000),
        ({"type": "audio/pcm", "rate": 16000}, 16000),
    ],
)
@pytest.mark.asyncio
async def test_a_declared_input_rate_is_followed(session, fmt, rate):
    s, engine, socket = session
    s.dialect = "ga"
    words = {"type": "realtime", "audio": {"input": {"format": fmt}}}
    await s._handle_event({"type": "session.update", "session": words})
    assert socket.sent[-1]["session"]["audio"]["input"]["format"]["rate"] == rate
    audio = base64.b64encode(tone(rate)).decode()
    await s._handle_event({"type": "input_audio_buffer.append", "audio": audio})
    [(sound, _)] = engine.row.inputs
    assert abs(pitch(sound) - 440) < 2
    await s._duplex.close()


@pytest.mark.asyncio
async def test_telephone_sound_is_decoded_and_resampled(session):
    s, engine, _ = session
    await s._handle_event(
        {"type": "session.update", "session": {"input_audio_format": "g711_ulaw"}}
    )
    audio = base64.b64encode(b"\xff" * 8001).decode()
    await s._handle_event({"type": "input_audio_buffer.append", "audio": audio})
    [(sound, _)] = engine.row.inputs
    assert sound.shape == (16000,) and np.abs(sound).max() < 1e-3
    await s._duplex.close()


FIRST_MESSAGE = {  # what an ordinary Realtime client sends when it connects
    "modalities": ["text", "audio"],
    "voice": "marin",
    "instructions": "Be brief.",
    "input_audio_format": "pcm16",
    "output_audio_format": "pcm16",
    "input_audio_transcription": {"model": "whisper-1"},
    "turn_detection": {"type": "server_vad", "threshold": 0.5},
    "tool_choice": "auto",
    "temperature": 0.8,
    "max_response_output_tokens": "inf",
}


@pytest.mark.parametrize("dialect", ["beta", "ga"])
@pytest.mark.asyncio
async def test_an_ordinary_client_can_connect_to_a_live_talk(session, dialect):
    s, engine, socket = session
    s.dialect = dialect
    words = FIRST_MESSAGE
    if dialect == "ga":
        words = {
            "type": "realtime",
            "output_modalities": ["audio"],
            "instructions": "Be brief.",
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "transcription": {"model": "gpt-4o-transcribe"},
                    "turn_detection": {"type": "semantic_vad"},
                    "noise_reduction": {"type": "near_field"},
                },
                "output": {"voice": "marin", "speed": 1.1},
            },
        }
    await s._handle_event({"type": "session.update", "session": words})
    assert socket.sent[-1]["type"] == "session.updated", socket.sent[-1]
    assert s.session.turn_detection is None
    assert s.session.input_audio_transcription["model"]  # captions, when it is there
    assert s.session.modalities == ["audio"] and s.session.voice == "alloy"
    await s._handle_event({"type": "response.create"})
    # sent again while the talk goes on, as some clients do: nothing that holds has changed
    await s._handle_event({"type": "session.update", "session": words})
    assert socket.sent[-1]["type"] == "session.updated", socket.sent[-1]
    await s._duplex.close()


def test_a_picture_of_a_camera_or_screen_is_shrunk_to_what_the_model_sees():
    def url(size):
        raw = io.BytesIO()
        Image.new("RGB", size).save(raw, "PNG")
        return "data:image/png;base64," + base64.b64encode(raw.getvalue()).decode()

    assert duplex.picture_of(url((1280, 720))).size == (1024, 576)
    with pytest.raises(ValueError, match="4096"):
        duplex.picture_of(url((5000, 8)))


@pytest.mark.parametrize("dialect", ["beta", "ga"])
@pytest.mark.asyncio
async def test_typed_words_and_an_app_event_go_to_the_row(session, dialect):
    s, engine, socket = session
    s.dialect = dialect
    message = {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "现在几点?"}],
    }
    await s._handle_event({"type": "conversation.item.create", "item": message})
    event = {"type": "x_yunshu.duplex.app_event", "kind": "timer", "text": "Time is up"}
    await s._handle_event(event)
    assert socket.sent[-1]["type"] == "x_yunshu.duplex.app_event.added"
    assert list(engine.row.results) == [
        ("type_text", ("现在几点?",)),
        ("app_event", ("timer", "Time is up")),
    ]
    await s._handle_event({"type": "x_yunshu.duplex.app_event", "text": "done"})
    assert engine.row.results.pop() == ("app_event", ("event", "done"))
    for bad in (
        {**event, "kind": "no spaces"},
        {**event, "text": "x" * 2001},
        {**event, "text": ""},
    ):
        await s._handle_event(bad)
        assert socket.sent[-1]["type"] == "error"
    assert len(engine.row.results) == 2
    await s._duplex.close()


@pytest.mark.parametrize("dialect", ["beta", "ga"])
@pytest.mark.asyncio
async def test_the_session_it_was_given_can_be_sent_back(session, dialect):
    """What the session says about its models is read only: sent back, it is ignored, not refused."""
    s, engine, socket = session
    s.dialect = dialect
    await s._handle_event({"type": "session.update", "session": {}})
    given = socket.sent[-1]["session"]
    assert "x_yunshu_model" in given
    await s._handle_event({"type": "session.update", "session": given})
    assert socket.sent[-1]["type"] == "session.updated", socket.sent[-1]
    await s._duplex.close()


class Ears:
    """A transcriber: it says what it was given, and waits when asked to."""

    def __init__(self):
        self.heard = []

    async def transcribe(self, path, **kwargs):
        import wave

        with wave.open(path, "rb") as wav:
            self.heard.append((wav.getnframes() / wav.getframerate(), kwargs))
        return {"text": "你好"}


def captions_session(session, ears):
    s, engine, socket = session
    entries = (
        [SimpleNamespace(model_id="ears", is_loaded=True, engine=ears)] if ears else []
    )
    s.registry = SimpleNamespace(
        model_manager=SimpleNamespace(
            list_entries=lambda: entries,
            resolve_model_id=lambda name: name,
            get_entry=lambda name: None,
        )
    )
    return s, engine, socket


def one_second(level):
    wave_ = np.sin(2 * np.pi * 300 * np.arange(24000) / 24000) * level
    return base64.b64encode(wave_.astype("<i2").tobytes()).decode()


async def talk(s, engine, seconds):
    for level in seconds:
        await s._handle_event(
            {"type": "input_audio_buffer.append", "audio": one_second(level)}
        )
        engine.row.inputs.clear()  # the model takes them
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_captions_come_from_the_served_recognition_beside_the_talk(session):
    ears = Ears()
    s, engine, socket = captions_session(session, ears)
    await s._handle_event(
        {
            "type": "session.update",
            "session": {
                "input_audio_transcription": {"model": "whisper-1", "language": "zh"}
            },
        }
    )
    await talk(s, engine, [0, 8000, 8000, 0, 0])
    await until(
        lambda: any(e["type"].endswith("transcription.completed") for e in socket.sent)
    )
    done = next(e for e in socket.sent if e["type"].endswith("completed"))
    item = s.conversation.get_item(done["item_id"])
    facts = s.session.to_dict()["x_yunshu_duplex"]
    assert facts["captions"] == "input_audio_transcription.model"
    assert done["transcript"] == "你好" and item.role == "user"
    assert item.content[0]["transcript"] == "你好"
    [(seconds, kwargs)] = ears.heard
    assert 1.8 < seconds < 3.2  # the voiced stretch with its lead and the quiet end
    await s._duplex.close()


@pytest.mark.asyncio
async def test_captions_wait_while_the_talk_computes_a_second(session):
    ears = Ears()
    s, engine, socket = captions_session(session, ears)
    await s._handle_event(
        {
            "type": "session.update",
            "session": {"input_audio_transcription": {"model": "ears"}},
        }
    )
    engine.row.inputs.clear()
    await s._handle_event({"type": "response.create"})
    for level in (8000, 0):
        await s._handle_event(
            {"type": "input_audio_buffer.append", "audio": one_second(level)}
        )
    assert engine.row.ready  # two seconds wait for the model
    await asyncio.sleep(0.1)
    assert not ears.heard
    engine.row.inputs.clear()
    await until(lambda: ears.heard)
    await s._duplex.close()


@pytest.mark.parametrize("words", [None, {}, {"language": "zh"}])
@pytest.mark.asyncio
async def test_no_model_named_means_no_captions(session, words):
    s, engine, socket = captions_session(session, Ears())
    await s._handle_event(
        {"type": "session.update", "session": {"input_audio_transcription": words}}
    )
    await talk(s, engine, [8000, 0, 0])
    assert s.session.input_audio_transcription is None
    assert not any("transcription" in e["type"] for e in socket.sent)
    await s._duplex.close()


@pytest.mark.asyncio
async def test_a_missing_recognition_is_an_error_on_the_caption_and_the_talk_goes_on(
    session,
):
    s, engine, socket = captions_session(session, None)
    await s._handle_event(
        {
            "type": "session.update",
            "session": {"input_audio_transcription": {"model": "nobody"}},
        }
    )
    assert any(e.get("error", {}).get("code") == "model_not_found" for e in socket.sent)
    await talk(s, engine, [8000, 0, 0])
    await until(
        lambda: any(e["type"].endswith("transcription.failed") for e in socket.sent)
    )
    assert not s._duplex.closed
    await talk(s, engine, [0])
    await s._duplex.close()


@pytest.mark.asyncio
async def test_disabling_captions_discards_the_partial_utterance(session):
    s, engine, socket = captions_session(session, Ears())
    await s._handle_event(
        {
            "type": "session.update",
            "session": {"input_audio_transcription": {"model": "ears"}},
        }
    )
    await talk(s, engine, [8000])
    old = s._duplex.captions
    assert old.speaking and old.heard
    await s._handle_event(
        {"type": "session.update", "session": {"input_audio_transcription": None}}
    )
    assert s._duplex.captions is None
    assert not old.heard and not old.rest and not old.lead
    await s._handle_event(
        {
            "type": "session.update",
            "session": {"input_audio_transcription": {"model": "ears"}},
        }
    )
    await talk(s, engine, [0, 0])
    assert not any("transcription.completed" in e["type"] for e in socket.sent)
    await s._duplex.close()


@pytest.mark.asyncio
async def test_caption_close_releases_all_queued_audio(session):
    from yunshu_gateway.realtime.duplex_captions import Captions, WAITING

    s, engine, _ = session
    live = duplex.DuplexRealtime(s)
    live.row = engine.row
    # A computing talk keeps ASR from starting; the waiting audio must stay bounded.
    engine.row.inputs.append((None, None))
    captions = Captions(s, live)
    for _ in range(WAITING + 20):
        captions.heard = bytearray(b"\0" * 32000)
        await captions._end()
    assert captions.stretches.qsize() <= WAITING
    await captions.close()
    assert captions.stretches.empty()


@pytest.mark.asyncio
async def test_changing_captions_fails_queued_items_and_restarts_cleanly(session):
    s, engine, socket = captions_session(session, Ears())
    await s._handle_event(
        {
            "type": "session.update",
            "session": {"input_audio_transcription": {"model": "ears"}},
        }
    )
    await talk(s, engine, [8000])
    captions = s._duplex.captions
    engine.row.inputs.append((None, None))  # keep recognition waiting
    await captions._end()
    await asyncio.sleep(0)
    ids = {
        e["item"]["id"] for e in socket.sent if e["type"] == "conversation.item.created"
    }
    await s._handle_event(
        {
            "type": "session.update",
            "session": {
                "input_audio_transcription": {"model": "ears", "language": "zh"}
            },
        }
    )
    failed = {
        e["item_id"] for e in socket.sent if e["type"].endswith("transcription.failed")
    }
    assert ids and failed == ids
    assert captions.stretches.empty() and s._duplex.captions is None
    await s._duplex.close()


@pytest.mark.asyncio
async def test_caption_cancel_waits_for_recognition_before_removing_its_wav(session):
    from pathlib import Path

    class SlowEars:
        def __init__(self):
            self.started = asyncio.Event()
            self.cleaned = False
            self.path = None
            self.existed_during_cleanup = False

        async def transcribe(self, path):
            self.path = Path(path)
            self.started.set()
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                self.existed_during_cleanup = self.path.exists()
                self.cleaned = True

    ears = SlowEars()
    s, engine, _ = captions_session(session, ears)
    await s._handle_event(
        {
            "type": "session.update",
            "session": {"input_audio_transcription": {"model": "ears"}},
        }
    )
    await talk(s, engine, [8000, 0, 0])
    await asyncio.wait_for(ears.started.wait(), 3)
    await s._duplex.close()
    assert ears.cleaned and ears.existed_during_cleanup
    assert not ears.path.exists()


@pytest.mark.asyncio
async def test_an_empty_caption_still_finishes_the_created_item(session):
    class QuietEars:
        async def transcribe(self, path):
            return {"text": ""}

    s, engine, socket = captions_session(session, QuietEars())
    await s._handle_event(
        {
            "type": "session.update",
            "session": {"input_audio_transcription": {"model": "ears"}},
        }
    )
    await talk(s, engine, [8000, 0, 0])
    await s._duplex.captions.worker
    created = [e for e in socket.sent if e["type"] == "conversation.item.created"]
    completed = [
        e for e in socket.sent if e["type"].endswith("transcription.completed")
    ]
    assert len(created) == len(completed) == 1
    assert completed[0]["item_id"] == created[0]["item"]["id"]
    assert completed[0]["transcript"] == ""
    assert (
        s.conversation.get_item(completed[0]["item_id"]).content[0]["transcript"] == ""
    )
    await s._duplex.close()


@pytest.mark.asyncio
async def test_hours_of_queued_captions_keep_bounded_audio_and_history(session):
    from yunshu_engine import settings
    from yunshu_gateway.realtime.duplex_captions import Captions, LONGEST, WAITING

    settings.set_override("YUNSHU_REALTIME_MAX_CONVERSATION_ITEMS", 5)
    s, engine, _ = session
    live = duplex.DuplexRealtime(s)
    live.row = engine.row
    engine.row.inputs.append((None, None))
    captions = Captions(s, live)
    try:
        # 360 twenty-second stretches represent two hours with recognition held behind the talk.
        for _ in range(360):
            captions.heard = bytearray(LONGEST)
            await captions._end()
        assert captions.stretches.qsize() <= WAITING
        assert len(s.conversation.items) == 5
        assert not captions.heard
    finally:
        await captions.close()
        settings.clear_overrides()


@pytest.mark.asyncio
async def test_two_talks_have_distinct_caption_items_and_event_order(
    session, monkeypatch
):
    first = captions_session(session, Ears())
    socket, engine = Socket(), Engine()
    second_session = RealtimeSession(socket, SimpleNamespace(model_manager=None))
    monkeypatch.setattr(second_session, "_resolve_engine", lambda: engine)
    duplex.configure(second_session)
    second = captions_session((second_session, engine, socket), Ears())
    for s, _, _ in (first, second):
        await s._handle_event(
            {
                "type": "session.update",
                "session": {"input_audio_transcription": {"model": "ears"}},
            }
        )
    try:
        await asyncio.gather(*(talk(s, e, [8000, 0, 0]) for s, e, _ in (first, second)))
        await asyncio.gather(
            *(s._duplex.captions.worker for s, _, _ in (first, second))
        )
        ids = []
        for s, _, wire in (first, second):
            created = next(
                i
                for i, ev in enumerate(wire.sent)
                if ev["type"] == "conversation.item.created"
            )
            completed = next(
                i
                for i, ev in enumerate(wire.sent)
                if ev["type"].endswith("transcription.completed")
            )
            assert created < completed
            item_id = wire.sent[created]["item"]["id"]
            assert wire.sent[completed]["item_id"] == item_id
            assert s.conversation.has_item(item_id)
            ids.append(item_id)
        assert ids[0] != ids[1]
        assert not first[0].conversation.has_item(ids[1])
        assert not second[0].conversation.has_item(ids[0])
    finally:
        await asyncio.gather(*(s._duplex.close() for s, _, _ in (first, second)))
