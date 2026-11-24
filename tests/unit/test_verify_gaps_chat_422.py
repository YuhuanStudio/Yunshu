"""Why ``console_backend_gaps_routes`` answers 422 on the scripted engine.

Its chat step asks for ``response_format`` json_schema ``{ok: const true}``. The request is well formed (the gateway
accepts it with a 200 when the output is the schema's JSON); the 422 the scripted engine gets is the gateway's own
final output check (``invalid_structured_output``) rejecting the scripted reply ``Hello there!``, which is not JSON.
The first test proves the cell's request body is valid, the second is the negative control that the reply alone
causes the 422. The cell stays MODEL_ONLY because a real engine's constrained decoding is what produces the JSON.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from tests.support.wire_harness import Script, install  # noqa: E402
from yunshu_verify.spec import load_cells  # noqa: E402

CELL = next(c for c in load_cells() if c.id == "console_backend_gaps_routes")
CHAT_STEP = CELL.params["step"][0]


def _chat(monkeypatch, pieces):
    client, _ = install(monkeypatch, Script(pieces=pieces))
    body = {**CHAT_STEP["json"], "model": "scripted"}
    with client:
        return client.post(
            CHAT_STEP["path"], json=body, headers=CHAT_STEP.get("headers", {})
        )


def test_cell_request_is_accepted_when_the_reply_matches_its_schema(monkeypatch):
    resp = _chat(monkeypatch, ['{"ok":', " true}"])
    assert resp.status_code == 200, resp.text


def test_scripted_plain_reply_is_the_422_not_the_request(monkeypatch):
    resp = _chat(monkeypatch, ["Hello", " there", "!"])
    assert resp.status_code == 422, resp.text
    err = resp.json()["error"]
    assert err["type"] == "invalid_structured_output"
    assert "not valid JSON" in err["message"]
