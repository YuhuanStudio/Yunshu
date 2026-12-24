"""``computer_toolset_20260801``: the members are offered and the call names the toolset (B-147)."""

from __future__ import annotations

import json

import pytest

from tests.support.wire_clients import tool_text
from tests.support.wire_harness import Script, install

TOOLSET = {"type": "computer_toolset_20260801"}
ASK = [{"role": "user", "content": "scroll down"}]


def _post(client, tools, **extra):
    body = {"model": "scripted", "max_tokens": 64, "messages": ASK, "tools": tools}
    return client.post("/v1/messages", json={**body, **extra})


@pytest.mark.parametrize("stream", [False, True])
def test_a_member_call_carries_the_toolset_name(monkeypatch, stream):
    call = tool_text("scroll", {"scroll_direction": "down", "scroll_amount": 3})
    client, _ = install(monkeypatch, Script(pieces=[call]))
    r = _post(client, [TOOLSET], stream=stream)
    assert r.status_code == 200, r.text
    if stream:
        blocks = [
            json.loads(line[6:])["content_block"]
            for line in r.text.splitlines()
            if line.startswith("data: ") and '"content_block_start"' in line
        ]
    else:
        blocks = r.json()["content"]
    [use] = [b for b in blocks if b["type"] == "tool_use"]
    assert use["name"] == "scroll" and use["toolset_name"] == "computer"


def test_the_members_are_offered_and_a_disabled_one_is_not(monkeypatch):
    client, engine = install(monkeypatch)
    off = {**TOOLSET, "configs": {"zoom": {"enabled": False}}}
    assert _post(client, [off]).status_code == 200
    seen = json.dumps(engine.calls[-1], default=str)
    assert "left_click_drag" in seen and "hold_key" in seen and '"zoom"' not in seen


@pytest.mark.parametrize(
    "tools",
    [
        [{**TOOLSET, "display_width_px": 1}],
        [{**TOOLSET, "configs": {"nope": {}}}],
        [TOOLSET, {"type": "computer_20251124", "name": "computer"}],
    ],
)
def test_what_the_reference_refuses_is_a_400(monkeypatch, tools):
    client, _ = install(monkeypatch)
    assert _post(client, tools).status_code == 400


def test_the_next_turn_with_the_toolset_result_is_accepted(monkeypatch):
    client, _ = install(monkeypatch)
    use = {"type": "tool_use", "id": "toolu_1", "name": "screenshot", "input": {}}
    result = {"type": "tool_result", "tool_use_id": "toolu_1", "content": "OK"}
    messages = [
        *ASK,
        {"role": "assistant", "content": [{**use, "toolset_name": "computer"}]},
        {"role": "user", "content": [{**result, "toolset_name": "computer"}]},
    ]
    assert _post(client, [TOOLSET], messages=messages).status_code == 200
