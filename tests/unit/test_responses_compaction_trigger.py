"""Codex remote compaction v2: ``/v1/responses`` whose input ends in a ``compaction_trigger`` item answers with
exactly one ``compaction`` item, which later turns send back (B-530)."""

import json
import sys

from tests.support.harness_path import harness_path
from tests.support.wire_harness import Script, install

sys.path.insert(0, str(harness_path("agent_compat")))
import stream_check  # noqa: E402

HISTORY = [
    {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "the code is 41"}],
    },
    {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "noted"}],
    },
]
TRIGGER = {"type": "compaction_trigger"}


def _events(resp):
    return [
        json.loads(line[6:])
        for line in resp.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


def _post(client, items, **kw):
    body = {"model": "m", "input": items, "instructions": "be brief", "store": False}
    return client.post("/v1/responses", json={**body, **kw})


def test_streamed_trigger_answers_one_compaction_item(monkeypatch):
    client, engine = install(monkeypatch, Script(pieces=["Summary: ", "code 41."]))
    r = _post(client, [*HISTORY, TRIGGER], stream=True)
    assert r.status_code == 200
    evs = _events(r)
    assert not stream_check.check_responses_stream([(e["type"], e) for e in evs]), evs
    done = [e["item"] for e in evs if e["type"] == "response.output_item.done"]
    assert [i["type"] for i in done] == ["compaction"]
    last = evs[-1]
    assert last["type"] == "response.completed"
    assert last["response"]["id"] and last["response"]["usage"]["output_tokens"] >= 0
    # the next turn sends it back: the model reads the summary
    r = _post(
        client,
        [done[0], {"type": "message", "role": "user", "content": "which code?"}],
    )
    assert r.status_code == 200
    assert "code 41." in str(engine.calls[-1])


def test_non_streamed_trigger(monkeypatch):
    client, _ = install(monkeypatch, Script(pieces=["S."]))
    r = _post(client, [*HISTORY, TRIGGER])
    assert r.status_code == 200
    assert [i["type"] for i in r.json()["output"]] == ["compaction"]


def test_a_trigger_with_nothing_before_it_is_refused(monkeypatch):
    client, _ = install(monkeypatch, Script(pieces=["S."]))
    r = _post(client, [TRIGGER])
    assert r.status_code == 400
