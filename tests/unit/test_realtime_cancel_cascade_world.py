"""Realtime cascade through the real route: the LLM stream ending its own cancel event must not cancel the
TTS that follows (0 bytes of speech once), response.cancel reaches the engine call and the TTS, and declared
tools reach the text engine natively or through the system prompt."""

from __future__ import annotations

import base64

from tests.support.realtime_world import ScriptedEngine, ScriptedTTS, realtime_world

TOOLS = [
    {
        "type": "function",
        "name": "get_w",
        "description": "weather",
        "parameters": {"type": "object"},
    }
]


def test_llm_ending_its_own_event_does_not_silence_the_tts(monkeypatch):
    engine, tts = ScriptedEngine("Hello there.", end_own_event=True), ScriptedTTS()
    with realtime_world(engine, monkeypatch, tts=tts) as sock:
        sock.say("hi")
        events = sock.respond(modalities=["audio"])
    assert engine.calls[0]["cancel_event"] is not None
    assert tts.event_set_at_start is False
    audio = [e for e in events if e["type"] == "response.output_audio.delta"]
    assert sum(len(base64.b64decode(e["delta"])) for e in audio) == 1920
    assert events[-1]["response"]["status"] == "completed"


def test_response_cancel_reaches_the_llm_call(monkeypatch):
    engine = ScriptedEngine("Hello there.", hold=True)
    with realtime_world(engine, monkeypatch) as sock:
        sock.say("hi")
        sock.send({"type": "response.create", "response": {"modalities": ["text"]}})
        sock.until("response.output_text.delta")
        sock.send({"type": "response.cancel"})
        done = sock.until("response.done")[-1]
    assert engine.cancelled
    assert done["response"]["status"] == "cancelled"


def test_response_cancel_reaches_the_tts(monkeypatch):
    tts = ScriptedTTS(chunks=3, hold=True)
    with realtime_world(ScriptedEngine("Hello there."), monkeypatch, tts=tts) as sock:
        sock.say("hi")
        sock.send({"type": "response.create", "response": {"modalities": ["audio"]}})
        sock.until("response.output_audio.delta")
        sock.send({"type": "response.cancel"})
        done = sock.until("response.done")[-1]
    assert tts.cancelled
    assert done["response"]["status"] == "cancelled"


def test_native_tools_reach_the_engine_as_chat_tools(monkeypatch):
    engine = ScriptedEngine("ok", native_tools=True)
    with realtime_world(engine, monkeypatch) as sock:
        sock.say("weather?")
        sock.respond(modalities=["text"], tools=TOOLS, tool_choice="required")
    call = engine.calls[0]
    assert call["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "get_w",
                "description": "weather",
                "parameters": {"type": "object"},
            },
        }
    ]
    assert call["tool_choice"] == "required"
    assert "get_w" not in str(call["prompt"])  # not also pasted into the prompt


def test_prompt_tools_join_the_system_turn_when_the_template_has_none(monkeypatch):
    engine = ScriptedEngine("ok", native_tools=False)
    with realtime_world(engine, monkeypatch) as sock:
        sock.say("weather?")
        sock.respond(modalities=["text"], tools=TOOLS, tool_choice="required")
    call = engine.calls[0]
    assert "tools" not in call
    system = [m for m in call["prompt"] if m["role"] == "system"]
    assert (
        len(system) == 1
        and "get_w" in system[0]["content"]
        and "MUST call" in system[0]["content"]
    )


def test_no_tools_declared_leaves_the_engine_call_plain(monkeypatch):
    engine = ScriptedEngine("ok", native_tools=True)
    with realtime_world(engine, monkeypatch) as sock:
        sock.say("hi")
        sock.respond(modalities=["text"])
    assert "tools" not in engine.calls[0]
