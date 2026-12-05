"""Realtime honours tool_choice: with "none" a model reply that contains a tool call is a plain-text turn
(no function_call item, no markup in the stored transcript); "auto" still emits the call. Driven through the
real WebSocket route with a scripted engine."""

from __future__ import annotations

from tests.support.realtime_world import ScriptedEngine, realtime_world
from yunshu_gateway.realtime.session_config import SessionConfig

CALL = (
    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
)
TOOLS = [
    {
        "type": "function",
        "name": "get_weather",
        "description": "weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    }
]


def _items(events, kind):
    return [
        e["item"]
        for e in events
        if e["type"] == "response.output_item.done" and e["item"]["type"] == kind
    ]


def test_session_default_tool_choice_is_auto():
    assert SessionConfig().tool_choice == "auto"


def test_session_update_accepts_valid_tool_choice():
    s = SessionConfig()
    assert "tool_choice" in s.update({"tool_choice": "none"})
    assert s.tool_choice == "none"
    s.update({"tool_choice": "required"})
    assert s.tool_choice == "required"
    s.update({"tool_choice": {"type": "function", "function": {"name": "f"}}})
    assert s.tool_choice == {"type": "function", "function": {"name": "f"}}


def test_session_update_rejects_garbage_tool_choice():
    s = SessionConfig()
    s.update({"tool_choice": "none"})
    s.update({"tool_choice": 123})
    assert s.tool_choice == "none"
    s.update({"tool_choice": "bogus"})
    assert s.tool_choice == "none"


def test_auto_emits_the_call(monkeypatch):
    with realtime_world(ScriptedEngine(CALL), monkeypatch) as sock:
        sock.say("weather in Paris?")
        events = sock.respond(modalities=["text"], tools=TOOLS, tool_choice="auto")
    calls = _items(events, "function_call")
    assert [c["name"] for c in calls] == ["get_weather"]


def test_none_per_response_emits_no_call(monkeypatch):
    with realtime_world(ScriptedEngine(CALL), monkeypatch) as sock:
        sock.say("weather in Paris?")
        events = sock.respond(modalities=["text"], tools=TOOLS, tool_choice="none")
    assert _items(events, "function_call") == []
    assert events[-1]["response"]["status"] == "completed"
    # the markup is stripped from what the message item says
    assert "<tool_call>" not in str(_items(events, "message"))


def test_none_as_the_session_default_applies_to_every_response(monkeypatch):
    with realtime_world(ScriptedEngine(CALL), monkeypatch) as sock:
        sock.send(
            {
                "type": "session.update",
                "session": {"tool_choice": "none", "tools": TOOLS},
            }
        )
        sock.until("session.updated")
        sock.say("weather in Paris?")
        events = sock.respond(modalities=["text"])
    assert _items(events, "function_call") == []
