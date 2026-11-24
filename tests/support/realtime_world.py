"""A scripted engine behind the real Realtime WebSocket route, in process (CPU only).

``RealtimeWorld`` mounts ``routers.realtime`` on a FastAPI app, points the session's engine lookup at a
``ScriptedEngine`` and opens the socket through Starlette's TestClient, so a test drives the same receive loop,
event translation and response task a client does. The engine records every ``generate_stream`` call (the
keyword arguments the session passed) and replies with the scripted text, so a test asserts what the session
sent the engine and what the client saw, not how ``_generate_response`` is written.
"""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_gateway.routers import realtime as rt


class ScriptedEngine:
    """Replies with ``reply`` in ``pieces`` chunks; keeps each call's keyword arguments in ``calls``."""

    is_loaded = True

    def __init__(self, reply: str | list[str] = "Hello there.", pieces: int = 2, native_tools=False):
        self.reply = reply  # a list answers call N with reply[N] (the last one repeats)
        self.pieces = pieces
        self.calls: list[dict[str, Any]] = []
        self._native_tools = native_tools

    def supports_native_tools(self) -> bool:
        return self._native_tools

    async def generate_stream(self, prompt=None, **kw):
        self.calls.append({"prompt": prompt, **kw})
        text = self.reply
        if isinstance(text, list):
            text = text[min(len(self.calls) - 1, len(text) - 1)]
        step = max(1, -(-len(text) // self.pieces))
        for i in range(0, len(text), step):
            yield SimpleNamespace(
                token_text=text[i : i + step],
                finish_reason=None,
                prompt_tokens=7,
                completion_tokens=i // step + 1,
            )
        yield SimpleNamespace(
            token_text="", finish_reason="stop", prompt_tokens=7, completion_tokens=self.pieces
        )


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
def realtime_world(engine: ScriptedEngine, monkeypatch, path: str = "/v1/realtime"):
    """Open a session whose engine is ``engine``; yields the ``Socket`` after ``session.created``."""
    monkeypatch.setattr(rt.RealtimeSession, "_resolve_engine", lambda self: engine)
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(rt.router)
    with TestClient(app).websocket_connect(path) as ws:
        sock = Socket(ws)
        first = sock.recv()
        assert first["type"] == "session.created", first
        yield sock
