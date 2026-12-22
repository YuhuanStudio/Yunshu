"""semantic_vad: scripted ATD events drive speech events, barge-in and held drafts (no model, no MLX)."""

from __future__ import annotations

import asyncio
import struct
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.support.gateway_registry import registry
from yunshu_engine.turn_detect.decode_chain import (
    BG_SILENT,
    EV_BACKCHANNEL,
    EV_EAGER,
    EV_RESUMED,
    EV_TAKEN,
    EV_TURN_END,
)
from yunshu_gateway.realtime import events, semantic_turn
from yunshu_gateway.realtime import session as rt
from yunshu_gateway.realtime.conversation import ConversationItem


@pytest.fixture(autouse=True)
def _free_turn_model(monkeypatch):
    """Sessions of these tests are never closed: each test starts with the turn model unused."""
    from yunshu_gateway.realtime import semantic_turn

    monkeypatch.setattr(semantic_turn, "_users", set())


class FakeDetector:
    def __init__(self, script):
        self.script = list(script)
        self.calls: list[bool] = []

    def append(self, samples, playing):
        self.calls.append(playing)
        token = self.script.pop(0) if self.script else BG_SILENT
        return [SimpleNamespace(decoded=token, rule=None)]


def _pcm(ms=100):
    n = 24 * ms
    return struct.pack(f"<{n}h", *([1000] * n))


@pytest.fixture(autouse=True)
def _inline_mlx(monkeypatch):
    async def run(fn, *args):
        return fn(*args)

    monkeypatch.setattr(semantic_turn.executor, "run_on_mlx", run)


def _session(script):
    ws = MagicMock()
    ws.send_json = AsyncMock()
    s = rt.RealtimeSession(ws, registry())
    s.session.turn_detection = {"type": "semantic_vad"}
    det = FakeDetector(script)
    s._semantic = semantic_turn.SemanticTurn(s, detector_factory=lambda: det)
    s._detector = det
    s.wire = lambda: [c.args[0]["type"] for c in ws.send_json.call_args_list]
    return s


def _fake_generation(s, *, hold_open=None):
    """Replace the ASR commit and the generation with scripted events through the real send path."""

    async def commit(event, vad_trim=False):
        audio, item_id = event.pop("_snapshot")
        await s.send_event(
            events._event("input_audio_buffer.committed", item_id=item_id)
        )
        item = ConversationItem(
            item_id, "message", role="user", content=[{"type": "text", "text": "hi"}]
        )
        s.conversation.add_item(item)
        await s.send_event(
            events._event("conversation.item.created", item=item.to_dict())
        )
        return True

    async def create(event):
        await s.send_event(
            events._event(
                "response.created",
                response={
                    "id": "resp_1",
                    "modalities": ["audio"],
                    "status": "in_progress",
                },
            )
        )

        async def gen():
            try:
                await s.send_event(
                    events._event(
                        "response.audio.delta", delta="AAAA", response_id="resp_1"
                    )
                )
                if hold_open is not None:
                    await hold_open.wait()
                await s.send_event(
                    events._event(
                        "response.done",
                        response={"id": "resp_1", "status": "completed"},
                    )
                )
            finally:
                s._active_response = None

        s._active_response = asyncio.create_task(gen())
        s._active_modalities = ["audio"]

    s._handle_input_audio_buffer_commit = commit
    s._handle_response_create = create


async def _feed(s, n=1):
    for _ in range(n):
        chunk = _pcm()
        s._audio_buffer.extend(chunk)
        assert await s._semantic.ensure()
        await s._semantic.feed(chunk)


async def _settle(s):
    while s._lane_busy():
        await asyncio.wait({s._lane})
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_eager_holds_everything_until_turn_end():
    s = _session([EV_TAKEN, EV_EAGER, EV_TURN_END])
    _fake_generation(s)
    await _feed(s)
    assert s.wire() == ["input_audio_buffer.speech_started"]
    await _feed(s)  # eager: draft built, nothing visible
    await _settle(s)
    assert s.wire() == ["input_audio_buffer.speech_started"]
    assert any(
        it.role == "user" for it in s.conversation.items
    )  # the draft is in the conversation, unseen
    await _feed(s)  # turn end
    await _settle(s)
    wire = s.wire()
    assert wire[:4] == [
        "input_audio_buffer.speech_started",
        "input_audio_buffer.speech_stopped",
        "input_audio_buffer.committed",
        "conversation.item.created",
    ]
    assert (
        wire.index("response.created")
        < wire.index("response.audio.delta")
        < wire.index("response.done")
    )
    assert len(s._audio_buffer) == 0 and s._semantic._hold is None


@pytest.mark.asyncio
async def test_resumed_drops_the_draft_without_a_trace():
    gate = (
        asyncio.Event()
    )  # the draft's generation is still running when the user resumes
    s = _session([EV_TAKEN, EV_EAGER, EV_RESUMED])
    _fake_generation(s, hold_open=gate)
    await _feed(s)
    await _feed(s)
    await _settle(s)
    assert s._active_response is not None
    buffered = len(s._audio_buffer)
    await _feed(s)  # resumed
    await _settle(s)
    assert s.wire() == ["input_audio_buffer.speech_started"]
    assert not s.conversation.items
    assert s._active_response is None
    assert len(s._audio_buffer) >= buffered  # the audio stays for the real turn end
    assert s._semantic._hold is None and s._semantic.draft is None


@pytest.mark.asyncio
async def test_backchannel_while_playing_changes_nothing():
    s = _session([EV_BACKCHANNEL])
    _fake_generation(s)
    s._semantic._play_until = 10**12  # a reply is playing
    cancel = AsyncMock()
    s._handle_response_cancel = cancel
    await _feed(s)
    assert s.wire() == []
    cancel.assert_not_called()
    assert s._detector.calls == [True]


@pytest.mark.asyncio
async def test_turn_start_interrupts_only_an_active_response():
    s = _session([EV_TAKEN])
    cancel = AsyncMock()
    s._handle_response_cancel = cancel
    await _feed(s)
    cancel.assert_not_called()  # nothing to cancel: no response_cancel_not_active error
    s2 = _session([EV_TAKEN])
    s2._handle_response_cancel = cancel
    resp = MagicMock()
    resp.done.return_value = False
    s2._active_response = resp
    await _feed(s2)
    cancel.assert_awaited_once()
    assert s2.wire() == ["input_audio_buffer.speech_started"]


@pytest.mark.asyncio
async def test_turn_end_without_draft_generates_once():
    s = _session([EV_TAKEN, EV_TURN_END])
    seen = []

    async def respond(snapshot=None, *, respond=True):
        seen.append((len(snapshot[0]), respond))

    s._auto_commit_and_respond = respond
    await _feed(s, 2)
    await _settle(s)
    assert seen and seen[0][1] is True
    assert s.wire() == [
        "input_audio_buffer.speech_started",
        "input_audio_buffer.speech_stopped",
    ]


@pytest.mark.asyncio
async def test_create_response_false_commits_without_generating():
    s = _session([EV_TAKEN, EV_TURN_END])
    s.session.turn_detection = {"type": "semantic_vad", "create_response": False}
    seen = []

    async def respond(snapshot=None, *, respond=True):
        seen.append(respond)

    s._auto_commit_and_respond = respond
    await _feed(s, 2)
    await _settle(s)
    assert seen == [False]


def test_playing_clock_follows_audio_deltas_and_cancel():
    s = _session([])
    sem = s._semantic
    assert not sem.playing()
    sem.observe(
        {"type": "response.audio.delta", "delta": "A" * 4800}
    )  # 3600 bytes = 75 ms at 24 kHz
    assert sem.playing()
    sem.observe({"type": "response.done", "response": {"status": "cancelled"}})
    assert not sem.playing()


@pytest.mark.asyncio
async def test_dropping_a_draft_keeps_what_the_client_added():
    gate = asyncio.Event()
    s = _session([EV_TAKEN, EV_EAGER, EV_RESUMED])
    _fake_generation(s, hold_open=gate)
    await _feed(s)
    await _feed(s)
    await _settle(s)
    await s._handle_conversation_item_create(
        {
            "item": {
                "id": "item_mine",
                "type": "message",
                "role": "system",
                "content": [{"type": "input_text", "text": "note"}],
            }
        }
    )
    await _feed(s)  # resumed: the draft goes
    await _settle(s)
    assert [it.item_id for it in s.conversation.items] == ["item_mine"]


@pytest.mark.asyncio
async def test_releasing_a_draft_keeps_the_audio_after_the_turn_end():
    s = _session([EV_TAKEN, EV_EAGER, EV_TURN_END])
    _fake_generation(s)
    await _feed(s)
    await _feed(s)
    await _settle(s)
    blocker = asyncio.Event()
    s._lane_run(blocker.wait())  # the lane is busy when the turn ends
    await _feed(s)
    later = _pcm(40)
    s._audio_buffer.extend(later)  # the user goes on before the draft is released
    blocker.set()
    await _settle(s)
    assert bytes(s._audio_buffer) == later


@pytest.mark.asyncio
async def test_a_turn_ending_while_a_reply_runs_is_answered_after_it():
    s = _session([EV_TAKEN, EV_TURN_END])
    s.session.turn_detection = {"type": "semantic_vad", "interrupt_response": False}
    _fake_generation(s)
    running = asyncio.get_running_loop().create_future()
    s._active_response = running
    await _feed(s, 2)
    await asyncio.sleep(0.02)
    assert "input_audio_buffer.committed" not in s.wire()
    running.set_result(None)
    await _settle(s)
    assert "input_audio_buffer.committed" in s.wire()
    assert "response.created" in s.wire()


@pytest.mark.asyncio
async def test_an_eager_end_while_a_reply_runs_is_answered_too():
    s = _session([EV_TAKEN, EV_EAGER, EV_TURN_END])
    s.session.turn_detection = {"type": "semantic_vad", "interrupt_response": False}
    _fake_generation(s)
    running = asyncio.get_running_loop().create_future()
    s._active_response = running
    await _feed(s, 3)
    running.set_result(None)
    await _settle(s)
    assert "input_audio_buffer.committed" in s.wire()
    assert "response.created" in s.wire()


@pytest.mark.asyncio
async def test_a_place_on_the_turn_model_is_given_back_and_asked_for_again(
    monkeypatch,
):
    from yunshu_gateway.realtime import executor, semantic_turn
    from yunshu_gateway.realtime.session import RealtimeSession

    async def run(fn):
        return fn()

    monkeypatch.setattr(executor, "run_on_mlx", run)
    monkeypatch.setattr(semantic_turn, "_users", set())

    def session():
        s = RealtimeSession.__new__(RealtimeSession)
        s.session = SimpleNamespace(
            turn_detection={"type": "semantic_vad"}, to_dict=dict
        )
        s.sent = []

        async def send(event):
            s.sent.append(event)

        s.send_event = send
        s._vad_speaking = False
        s._semantic = semantic_turn.SemanticTurn(s, detector_factory=object)
        return s

    # no limit unless one is set
    free = [session() for _ in range(4)]
    assert all([await s._semantic.ensure() for s in free])
    for s in free:
        s._semantic.close()
    monkeypatch.setenv("YUNSHU_REALTIME_TURN_SESSIONS", "1")
    first, second = session(), session()
    assert await first._semantic.ensure()
    assert not await second._semantic.ensure()
    assert not await second._semantic.ensure()
    notices = [e for e in second.sent if "x_yunshu_notice" in e]
    assert len(notices) == 1 and "energy VAD" in notices[0]["x_yunshu_notice"]
    # the first one turns detection over to the energy VAD: its place is free
    first.session.turn_detection = {"type": "server_vad"}
    first._leave_turn_model()
    assert first._semantic is None
    second._vad_speaking = True
    assert not await second._semantic.ensure()  # not within a turn
    second._vad_speaking = False
    assert await second._semantic.ensure()


@pytest.mark.asyncio
async def test_a_detector_that_hears_no_speech_is_released_and_sound_wakes_it(
    monkeypatch,
):
    """B-517: an open microphone in a quiet room is above any fixed silence level; the detector's own verdict is
    what counts."""
    from yunshu_engine.memory_ledger import get_ledger
    from yunshu_gateway.realtime import executor, semantic_turn

    async def run(fn):
        return fn()

    class Detector:
        no_onset = 0

        def state_bytes(self):
            return 7

    monkeypatch.setattr(executor, "run_on_mlx", run)
    monkeypatch.setattr(semantic_turn, "_users", set())
    session = SimpleNamespace(_vad_speaking=False)
    turn = semantic_turn.SemanticTurn(session, detector_factory=Detector)

    def audio(level):
        return level.to_bytes(2, "little") * 2400

    room, speech = audio(200), audio(2000)  # -44 dBFS of room noise
    assert await turn.ensure()
    rows = {r["owner"]: r for r in get_ledger().snapshot()}
    assert rows["realtime:turn_model"]["bytes"] >= 7
    assert not turn.sleeps(room, 24000, busy=False)
    turn.detector.no_onset = 562  # just under three minutes of no speech
    assert not turn.sleeps(room, 24000, busy=False)
    turn.detector.no_onset = 563
    assert not turn.sleeps(room, 24000, busy=True)  # a reply in progress keeps it
    assert turn.sleeps(room, 24000, busy=False) and turn.detector is None
    assert not semantic_turn._users
    assert turn.sleeps(room, 24000, busy=False)  # the same room does not wake it
    assert not turn.sleeps(speech, 24000, busy=False)
    assert await turn.ensure() and turn.detector is not None
    turn.close()
