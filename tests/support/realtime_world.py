"""A scripted engine behind the real Realtime WebSocket route, in process (CPU only).

``RealtimeWorld`` mounts ``routers.realtime`` on a FastAPI app, points the session's engine lookup at a
``ScriptedEngine`` and opens the socket through Starlette's TestClient, so a test drives the same receive loop,
event translation and response task a client does. The engine records every ``generate_stream`` call (the
keyword arguments the session passed) and replies with the scripted text, so a test asserts what the session
sent the engine and what the client saw, not how ``_generate_response`` is written.
"""

from __future__ import annotations

import asyncio
import contextlib
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_gateway.routers import realtime as rt


# the fields the output pipeline reads from every engine chunk
_PIPELINE_FIELDS = dict(
    error=None,
    reasoning_tokens=0,
    cached_tokens=0,
    current_state=None,
    logprobs=None,
)


class ScriptedEngine:
    """Replies with ``reply`` in ``pieces`` chunks; keeps each call's keyword arguments in ``calls``."""

    is_loaded = True

    def __init__(
        self,
        reply: str | list[str] = "Hello there.",
        pieces: int = 2,
        native_tools=False,
        end_own_event=False,
        hold=False,
    ):
        self.reply = reply  # a list answers call N with reply[N] (the last one repeats)
        self.pieces = pieces
        self.calls: list[dict[str, Any]] = []
        self._native_tools = native_tools
        self.end_own_event = end_own_event  # set the call's cancel event at the end, like a stream teardown
        self.hold = (
            hold  # after the first piece wait (<= 5 s) for the call's cancel event
        )
        self.cancelled = False  # the held call saw its event set

    def supports_native_tools(self) -> bool:
        return self._native_tools

    async def generate_stream(self, prompt=None, **kw):
        self.calls.append({"prompt": prompt, **kw})
        text = self.reply
        if isinstance(text, list):
            text = text[min(len(self.calls) - 1, len(text) - 1)]
        step = max(1, -(-len(text) // self.pieces))
        ev = kw.get("cancel_event")
        for i in range(0, len(text), step):
            if self.hold and i:
                # the session may cancel the task right after it sets the event
                with contextlib.suppress(TimeoutError, asyncio.CancelledError):
                    await asyncio.wait_for(ev.wait(), 5)
                self.cancelled = ev.is_set()
                return
            yield SimpleNamespace(
                token_text=text[i : i + step],
                finish_reason=None,
                prompt_tokens=7,
                completion_tokens=i // step + 1,
                **_PIPELINE_FIELDS,
            )
        if self.end_own_event and ev is not None:
            ev.set()
        yield SimpleNamespace(
            token_text="",
            finish_reason="stop",
            prompt_tokens=7,
            completion_tokens=self.pieces,
            **_PIPELINE_FIELDS,
        )


class ScriptedTTS:
    """A TTS engine: one 20 ms-multiple PCM16 chunk at 24 kHz per ``chunks``; records what it was handed."""

    is_loaded = True
    sample_rate = 24000

    def __init__(self, chunks: int = 1, samples: int = 960, hold=False):
        self.chunks, self.samples, self.hold = chunks, samples, hold
        self.calls: list[dict[str, Any]] = []
        self.event_set_at_start: bool | None = None
        self.cancelled = False

    async def synthesize(self, text, voice=None):  # presence marks it a TTS engine
        raise AssertionError("the session streams")

    async def synthesize_stream(self, text, voice=None, cancel_event=None):
        self.calls.append({"text": text, "voice": voice, "cancel_event": cancel_event})
        self.event_set_at_start = (
            cancel_event.is_set() if cancel_event is not None else None
        )
        for i in range(self.chunks):
            if i and self.hold:
                # the session may cancel the task right after it sets the event
                with contextlib.suppress(TimeoutError, asyncio.CancelledError):
                    await asyncio.wait_for(cancel_event.wait(), 5)
                self.cancelled = cancel_event.is_set()
                return
            yield {"audio": b"\x01\x00" * self.samples, "is_final": False}
        yield {"audio": b"", "is_final": True}


class _Manager:
    def __init__(self, tts):
        entry = SimpleNamespace(is_loaded=True, engine=tts)
        self._entries = [entry]

    def list_entries(self):
        return self._entries


class Socket:
    """The client end of one session."""

    def __init__(self, ws):
        self.ws = ws
        self.events: list[dict] = []

    def send(self, event: dict) -> None:
        self.ws.send_json(event)

    def recv(self) -> dict:
        ev = self.ws.receive_json()
        self.events.append(ev)
        return ev

    def until(self, event_type: str) -> list[dict]:
        """Receive events up to and including the first ``event_type``; returns them."""
        got = []
        while len(got) < 200:
            ev = self.recv()
            got.append(ev)
            if ev["type"] == event_type:
                return got
        raise AssertionError(f"no {event_type} in {[e['type'] for e in got][-10:]}")

    def say(self, text: str) -> None:
        """Add a user text item (the GA dialect the route speaks by default)."""
        self.send(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": text}],
                },
            }
        )
        self.until("conversation.item.done")

    def respond(self, **response) -> list[dict]:
        """response.create with the given per-response fields; returns the events up to response.done."""
        self.send({"type": "response.create", "response": response})
        return self.until("response.done")


@contextmanager
def realtime_world(
    engine: ScriptedEngine, monkeypatch, path: str = "/v1/realtime", tts=None
):
    """Open a session whose engine is ``engine`` (and whose TTS is ``tts``, a ``ScriptedTTS``); yields the
    ``Socket`` after ``session.created``."""
    if tts is not None:
        monkeypatch.setattr(registry(), "model_manager", _Manager(tts))
    monkeypatch.setattr(rt.RealtimeSession, "_resolve_engine", lambda self: engine)
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(rt.router)
    with TestClient(app).websocket_connect(path) as ws:
        sock = Socket(ws)
        first = sock.recv()
        assert first["type"] == "session.created", first
        yield sock
