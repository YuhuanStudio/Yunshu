"""The scripted-engine Realtime harness itself: a text turn through the real WebSocket route."""

from __future__ import annotations

from tests.support.realtime_world import ScriptedEngine, realtime_world


def test_text_turn_reaches_the_engine_and_streams_back(monkeypatch):
    engine = ScriptedEngine("Hello there.")
    with realtime_world(engine, monkeypatch) as sock:
        sock.say("hi")
        events = sock.respond(modalities=["text"])
    assert (
        "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")
        == "Hello there."
    )
    assert events[-1]["response"]["status"] == "completed"
    assert len(engine.calls) == 1
