"""A realtime response.create with conversation="none" (out-of-band) delivers its output to the client but
never enters the default conversation: the next normal turn's prompt must not contain the side query.
Driven through the real WebSocket route with a scripted engine."""

from __future__ import annotations

from tests.support.realtime_world import ScriptedEngine, realtime_world


def test_out_of_band_reply_is_not_in_the_next_turns_prompt(monkeypatch):
    engine = ScriptedEngine(["SIDE-QUERY-ANSWER", "MAIN-ANSWER"])
    with realtime_world(engine, monkeypatch) as sock:
        sock.say("the real question")
        sock.respond(modalities=["text"], conversation="none")
        sock.respond(modalities=["text"])
    assert "SIDE-QUERY-ANSWER" not in str(engine.calls[1]["prompt"])
    assert "the real question" in str(engine.calls[1]["prompt"])


def test_in_band_reply_is_in_the_next_turns_prompt(monkeypatch):
    # the control: without conversation="none" the previous reply is history
    engine = ScriptedEngine(["FIRST-ANSWER", "SECOND-ANSWER"])
    with realtime_world(engine, monkeypatch) as sock:
        sock.say("the real question")
        sock.respond(modalities=["text"])
        sock.respond(modalities=["text"])
    assert "FIRST-ANSWER" in str(engine.calls[1]["prompt"])


def test_out_of_band_still_emits_response_output_events(monkeypatch):
    engine = ScriptedEngine("SIDE")
    with realtime_world(engine, monkeypatch) as sock:
        sock.say("q")
        events = sock.respond(modalities=["text"], conversation="none")
    types = [e["type"] for e in events]
    assert "response.output_item.done" in types
    assert (
        "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")
        == "SIDE"
    )
    assert events[-1]["response"]["status"] == "completed"
    # but the assistant item is never announced as a conversation item
    assert not [e for e in events if e["type"].startswith("conversation.item.")]
