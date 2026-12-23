"""LM Studio's native paths, through the real app and a scripted engine (B-291)."""

from __future__ import annotations

from tests.support.wire_harness import Script, install

THINK = [("plan", "reasoning")]


def _events(raw: str) -> list[str]:
    return [line[7:] for line in raw.splitlines() if line.startswith("event: ")]


def test_v0_models_and_chat(monkeypatch):
    client, _ = install(monkeypatch, Script(pieces=["Hel", "lo"]))
    listed = client.get("/api/v0/models").json()
    assert listed["object"] == "list" and listed["data"]
    one = listed["data"][0]
    assert {"id", "type", "state", "max_context_length"} <= set(one)
    assert client.get(f"/api/v0/models/{one['id']}").json()["id"] == one["id"]
    reply = client.post(
        "/api/v0/chat/completions",
        json={"model": "scripted", "messages": [{"role": "user", "content": "hi"}]},
    ).json()
    assert reply["choices"][0]["message"]["content"] == "Hello"


def test_v1_chat_and_models(monkeypatch):
    client, _ = install(monkeypatch, Script(pieces=[*THINK, "Hel", "lo"]))
    assert client.get("/api/v1/models").json()["models"][0]["key"]
    reply = client.post(
        "/api/v1/chat", json={"model": "scripted", "input": "hi", "store": False}
    )
    assert reply.status_code == 200, reply.text
    body = reply.json()
    assert [i["type"] for i in body["output"]] == ["reasoning", "message"], body
    assert body["output"][1]["content"] == "Hello" and "response_id" not in body
    assert body["stats"]["total_output_tokens"] > 0


def test_v1_chat_stream(monkeypatch):
    client, _ = install(monkeypatch, Script(pieces=[*THINK, "Hel", "lo"]))
    raw = client.post(
        "/api/v1/chat", json={"model": "scripted", "input": "hi", "stream": True}
    ).text
    seen = _events(raw)
    assert seen[0] == "chat.start" and seen[-1] == "chat.end", raw
    order = [e for e in seen if not e.endswith(".delta")]
    assert order == [
        "chat.start",
        "reasoning.start",
        "reasoning.end",
        "message.start",
        "message.end",
        "chat.end",
    ]


def test_a_plugin_integration_is_refused(monkeypatch):
    client, _ = install(monkeypatch)
    r = client.post(
        "/api/v1/chat",
        json={"model": "scripted", "input": "x", "integrations": ["mcp/playwright"]},
    )
    assert r.status_code == 400
