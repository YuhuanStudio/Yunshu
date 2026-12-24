"""An interrupted native-omni reply closes its generators at once, so the Thinker row and the Talker stop."""

import asyncio
import contextlib
from unittest.mock import AsyncMock, MagicMock

import numpy as np

from tests.support.gateway_registry import registry
from yunshu_engine.omni_engine import OmniChunk, OmniEngine
from yunshu_gateway.realtime import conversation
from yunshu_gateway.realtime import session as rt
from yunshu_gateway.routers import omni


class _Speaking:
    """Speaks for ever; ``closed`` tells whether its turn was ended (where the driver row is released)."""

    sample_rate = 24000

    def __init__(self):
        self.closed = False

    async def stream(self, text, **kwargs):
        try:
            yield OmniChunk("text", "Hi there.", 0.0)
            while True:
                yield OmniChunk("audio", np.zeros(2400, np.float32), 0.0)
        finally:
            self.closed = True


def test_a_cancel_during_a_slow_send_closes_the_model_stream(monkeypatch):
    engine = _Speaking()
    monkeypatch.setattr(omni, "_get_omni_engine", lambda _r: engine)

    async def run():
        sending = asyncio.Event()

        async def send(event):
            if "audio.delta" in event["type"]:
                sending.set()
                await asyncio.sleep(60)  # a client that stopped reading

        ws = MagicMock()
        ws.send_json = send
        session = rt.RealtimeSession(ws, registry())
        session.conversation.add_item(
            conversation.ConversationItem(
                "u1",
                "message",
                role="user",
                content=[{"type": "input_text", "text": "hi"}],
            )
        )
        task = asyncio.create_task(
            session._generate_response_omni("r", "i", ["audio"], {})
        )
        await asyncio.wait_for(sending.wait(), 5)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        return engine.closed

    assert asyncio.run(run()) is True


def test_closing_a_turn_closes_the_driver_under_it():
    engine = OmniEngine.__new__(OmniEngine)
    closed = []

    async def driver(*args):
        try:
            while True:
                yield ("audio", np.zeros(10, np.float32))
        finally:
            closed.append(True)

    engine._iter_driver = driver
    engine.aload = AsyncMock()
    engine.speaker, engine._valid_speakers = "chelsie", {"chelsie"}
    engine.thinker_max = 8
    engine._neutralized = lambda conv: conv

    async def run():
        turn = engine.stream("hello")
        first = await turn.__anext__()
        await turn.aclose()
        return first.kind, list(closed)

    class _Lease:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *exc):
            return False

    engine._lease = _Lease
    kind, seen = asyncio.run(run())
    assert kind == "audio" and seen == [True]


def test_a_gone_speech_client_closes_the_model_stream(monkeypatch):
    engine = _Speaking()
    monkeypatch.setattr(omni, "_get_omni_engine", lambda _r: engine)
    monkeypatch.setattr(omni, "_check_permission", lambda *a: None)

    async def run():
        request = MagicMock()
        request.headers = {}
        response = await omni.omni_speech_stream(
            omni.OmniSpeechRequest(text="hello"), request
        )
        body = response.body_iterator
        await body.__anext__()
        await body.aclose()
        return engine.closed

    assert asyncio.run(run()) is True
