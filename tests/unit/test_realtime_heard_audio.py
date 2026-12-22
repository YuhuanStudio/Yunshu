"""A chat model that declares audio input hears the committed turn; text models keep the ASR cascade."""

import asyncio
import base64
import io
import wave
from types import SimpleNamespace

import pytest

from yunshu_gateway.realtime import heard_audio
from yunshu_gateway.realtime.conversation import Conversation, ConversationItem
from yunshu_gateway.realtime.session import RealtimeSession
from yunshu_gateway.realtime.session_config import SessionConfig

PCM = b"\x01\x00" * 2400


def engine(audio=True, many=True):
    return SimpleNamespace(
        audio_input=("all" if many else "last") if audio else None,
        generate_stream=lambda **_: None,
    )


def test_how_a_model_takes_audio_is_what_it_declares():
    assert heard_audio.audio_mode(engine()) == "all"
    assert heard_audio.audio_mode(engine(many=False)) == "last"
    assert heard_audio.audio_mode(engine(audio=False)) is None
    assert heard_audio.audio_mode(None) is None


class Asr:
    def __init__(self, gate):
        self.gate, self.calls = gate, 0

    async def transcribe(self, path):
        self.calls += 1
        return {"text": "hello there"}


def session(chat, asr=None, transcription=None):
    s = RealtimeSession.__new__(RealtimeSession)
    s.session = SimpleNamespace(
        input_audio_mode="direct",
        input_audio_format="pcm16",
        input_audio_transcription=transcription,
        instructions="be brief",
        model="chat",
    )
    s.conversation = Conversation("c")
    s.sent = []
    s._secret_kind = "realtime"
    s._key_id = None
    s._active_response = None
    s._last_user_audio = None
    s.registry = SimpleNamespace(
        model_manager=SimpleNamespace(
            list_entries=lambda: (
                [SimpleNamespace(is_loaded=True, engine=asr, model_id="asr")]
                if asr
                else []
            )
        )
    )
    s._resolve_engine = lambda: chat

    async def send(event):
        s.sent.append(event)

    async def ok():
        return True

    s.send_event = send
    s._check_key = ok
    return s


async def commit(s, item_id):
    return await s._handle_input_audio_buffer_commit({"_snapshot": (PCM, item_id)})


def parts(messages):
    return [
        [p["type"] for p in m["content"]]
        if isinstance(m["content"], list)
        else m["content"]
        for m in messages
    ]


@pytest.mark.asyncio
async def test_committed_audio_reaches_the_model_and_asr_runs_after_the_reply():
    asr = Asr(None)
    s = session(engine(), asr, transcription={})
    reply = asyncio.get_running_loop().create_future()
    s._active_response = reply
    assert await commit(s, "item_1")
    await asyncio.sleep(0.25)
    assert asr.calls == 0  # the reply has the GPU
    built = s._build_messages(audio="all")
    assert parts(built) == ["be brief", ["input_audio"]]
    data = built[1]["content"][0]["input_audio"]["data"]
    with wave.open(io.BytesIO(base64.b64decode(data))) as w:
        assert (w.getframerate(), w.readframes(w.getnframes())) == (24000, PCM)
    reply.set_result(None)
    await asyncio.wait(set(s._lane_tasks))
    item = s.conversation.items[0]
    assert item.content[0]["transcript"] == "hello there"
    assert "wav" not in item.to_dict()
    # the next turn keeps the first clip's bytes: same prompt prefix
    s._active_response = None
    s.session.input_audio_transcription = None
    assert await commit(s, "item_2")
    again = s._build_messages(audio="all")
    assert again[:2] == built
    assert parts(s._build_messages(audio="last"))[1:] == [
        "hello there",
        ["input_audio"],
    ]


@pytest.mark.asyncio
async def test_a_text_model_still_gets_the_transcript():
    s = session(engine(audio=False), Asr(None), transcription={})
    assert await commit(s, "item_1")
    assert parts(s._build_messages()) == ["be brief", "hello there"]
    assert s.conversation.items[0].wav is None


def test_old_audio_is_released_down_to_half_and_the_turn_stays():
    items = [ConversationItem(f"i{n}", "message", "user", []) for n in range(5)]
    for item in items:
        item.wav, item.heard = b"x" * 10, True
    heard_audio.keep_within(items, 45)
    assert [bool(i.wav) for i in items] == [False, False, False, True, True]
    s = session(engine())
    s.conversation.items = items
    assert parts(s._build_messages(audio="all"))[1:4] == [heard_audio.GONE] * 3


def test_a_client_audio_item_is_heard():
    s = session(engine())
    content = [{"type": "input_audio", "audio": base64.b64encode(PCM).decode()}]
    s.conversation.add_item(ConversationItem("i", "message", "user", content))
    assert parts(s._build_messages(audio="all"))[1] == ["input_audio"]
    # a model switched to text mid-session: the turn still happened
    assert parts(s._build_messages())[1] == heard_audio.GONE


@pytest.mark.asyncio
async def test_without_the_choice_a_hearing_model_still_gets_the_transcript():
    s = session(engine(), Asr(None), transcription={})
    s.session.input_audio_mode = None
    assert await commit(s, "item_1")
    assert s.conversation.items[0].wav is None
    assert parts(s._build_messages(audio=s._hears(engine()))) == [
        "be brief",
        "hello there",
    ]


def test_the_session_choice_beats_the_server_choice():
    assert heard_audio.chosen(None, "auto") == "transcript"
    assert heard_audio.chosen(None, "direct") == "direct"
    assert heard_audio.chosen("transcript", "direct") == "transcript"
    assert heard_audio.chosen("auto", "direct") == "transcript"
    config = SessionConfig()
    config.update({"input_audio_mode": "direct"})
    assert config.input_audio_mode == "direct"
    config.update({"input_audio_mode": "loud"})
    assert config.last_errors and config.input_audio_mode == "direct"


def test_the_engine_says_how_it_takes_audio():
    from yunshu_engine.engine import Engine

    e = Engine.__new__(Engine)
    e._has_audio, e._media_refusal = True, None
    e._processor = SimpleNamespace(supports_multiple_audio=True)
    assert e.audio_input == "all"
    e._processor = SimpleNamespace()
    assert e.audio_input == "last"
    e._has_audio = False
    assert e.audio_input is None
