"""A Codex tool set (freeform custom + namespace tools beside the hosted web_search) runs end to end
through the real routers: the loop's generation round takes the client-tools path, which answers with a
Responses stream, not an error (it surfaced as response.failed "generation failed" on a real model)."""

import json
import sys

import pytest

from tests.support.harness_path import harness_path
from tests.support.server_tools_helpers import FakeSearch
from tests.support.wire_harness import Script, install
from yunshu_gateway.server_tools import search

sys.path.insert(0, str(harness_path("agent_compat")))
import stream_check  # noqa: E402

PATCH = "*** Begin Patch\n*** Add File: a.txt\n+hi\n*** End Patch\n"
TOOLS = [
    {
        "type": "function",
        "name": "exec_command",
        "description": "Run a command",
        "parameters": {
            "type": "object",
            "properties": {"cmd": {"type": "string"}},
            "required": ["cmd"],
        },
    },
    {
        "type": "custom",
        "name": "apply_patch",
        "description": "Edit files",
        "format": {"type": "text"},
    },
    {
        "type": "namespace",
        "name": "multi_agent_v1",
        "description": "Sub-agents",
        "tools": [
            {
                "type": "function",
                "name": "close_agent",
                "description": "Close an agent",
                "parameters": {
                    "type": "object",
                    "properties": {"target": {"type": "string"}},
                    "required": ["target"],
                },
            }
        ],
    },
    {"type": "web_search", "external_web_access": True},
]


def _events(resp):
    out = []
    for block in resp.text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                out.append(json.loads(line[6:]))
    return out


def _post(monkeypatch, pieces):
    search.set_provider_for_tests(FakeSearch())
    client, engine = install(monkeypatch, Script(pieces=pieces))
    body = {"model": "m", "input": "edit a.txt", "tools": TOOLS, "stream": True}
    try:
        return client.post("/v1/responses", json=body), engine
    finally:
        search.set_provider_for_tests(None)


def test_codex_tools_with_web_search_answer_text(monkeypatch):
    r, _ = _post(monkeypatch, ["Done", "."])
    assert r.status_code == 200
    evs = _events(r)
    last = evs[-1]
    assert last["type"] == "response.completed", last.get("response", {}).get("error")
    out = last["response"]["output"]
    assert [i["type"] for i in out] == ["message"]
    assert out[0]["content"][0]["text"] == "Done."


def test_codex_tools_with_web_search_custom_call_reaches_the_client(monkeypatch):
    call = "<tool_call>" + json.dumps(
        {"name": "apply_patch", "arguments": {"input": PATCH}}
    )
    r, _ = _post(monkeypatch, [call + "</tool_call>"])
    evs = _events(r)
    assert evs[-1]["type"] == "response.completed", evs[-1]
    items = [i for i in evs[-1]["response"]["output"]]
    assert [i["type"] for i in items] == ["custom_tool_call"]
    assert items[0]["name"] == "apply_patch" and items[0]["input"] == PATCH


class _SwitchingSearch(FakeSearch):
    """A search backend that, once asked, makes the scripted model answer in text (the second round)."""

    def __init__(self, engine, answer):
        super().__init__()
        self.engine, self.answer = engine, answer

    async def search(self, query, **kw):
        self.engine.script = Script(pieces=[self.answer])
        return await super().search(query, **kw)


def _search_round(monkeypatch, prompt):
    engine_holder = {}
    search_call = (
        "<tool_call>"
        + json.dumps({"name": "web_search", "arguments": {"query": "yunshu"}})
        + "</tool_call>"
    )
    client, engine = install(monkeypatch, Script(pieces=[search_call]))
    engine_holder["e"] = engine
    search.set_provider_for_tests(_SwitchingSearch(engine, "It is a local engine."))
    body = {"model": "m", "input": prompt, "tools": TOOLS, "stream": True}
    try:
        return client.post("/v1/responses", json=body)
    finally:
        search.set_provider_for_tests(None)


@pytest.mark.parametrize("prompt", ["what is yunshu", "search the web for yunshu"])
def test_codex_tools_web_search_round_then_answer(monkeypatch, prompt):
    r = _search_round(monkeypatch, prompt)
    assert r.status_code == 200
    evs = _events(r)
    assert evs[-1]["type"] == "response.completed", evs[-1]
    out = evs[-1]["response"]["output"]
    assert [i["type"] for i in out] == ["web_search_call", "message"]
    assert out[0]["status"] == "completed"
    assert out[1]["content"][0]["text"] == "It is a local engine."
    # the stream is what the replay judges: a valid Responses event sequence
    events = [(e["type"], e) for e in evs]
    assert stream_check.check_responses_stream(events) == []
