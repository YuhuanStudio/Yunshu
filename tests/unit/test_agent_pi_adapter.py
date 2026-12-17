"""pi adapter: a recorded RPC stream (pi 1.10.0, ``--mode rpc``, scripted fake engine, the Yunshu approval gate loaded)."""

from __future__ import annotations

import json
from pathlib import Path

from yunshu_console.agent import events
from yunshu_console.agent.adapters.pi import MARKER, PiProcess
from yunshu_console.agent.harness import SessionSpec

FIXTURE = Path(__file__).parent.parent / "fixtures" / "agent" / "pi_events.json"


def replay() -> list[dict]:
    out: list[dict] = []
    proc = PiProcess(
        SessionSpec(
            "pi", Path("/work/project"), "fake-agent-model", "http://127.0.0.1:1", "k"
        ),
        out.append,
        ["pi"],
    )
    for rec in json.loads(FIXTURE.read_text()):
        proc.handle(rec)
    return out


def test_text_reasoning_and_tools_are_normalized():
    out = replay()
    assert "".join(e["delta"] for e in out if e["type"] == events.TEXT).startswith(
        "I will create hello.txt."
    )
    assert any(e["type"] == events.REASONING for e in out)
    tools = [e for e in out if e["type"] == events.TOOL]
    assert {(t["name"], t["status"]) for t in tools} == {
        ("write", "running"),
        ("write", "done"),
        ("bash", "running"),
        ("bash", "done"),
    }
    done = next(t for t in tools if t["name"] == "write" and t["status"] == "done")
    assert "+hello from the fake model" in done["diff"] and done["file"] == "hello.txt"


def test_the_gate_dialogs_become_approvals_for_edits_and_shell():
    out = replay()
    asks = [e for e in out if e["type"] == events.APPROVAL]
    assert [a["kind"] for a in asks] == ["edit", "shell"]
    assert (
        asks[0]["title"] == "Edit hello.txt"
        and "+hello from the fake model" in asks[0]["diff"]
    )
    assert asks[1]["title"] == "Run cat hello.txt" and asks[1]["options"] == [
        "once",
        "always",
        "reject",
    ]
    assert asks[0]["id"] and asks[0]["id"] != asks[1]["id"]
    assert {"type": "status", "state": "waiting_approval"} in out


def test_the_run_starts_running_and_ends_idle_with_usage():
    out = replay()
    states = [e["state"] for e in out if e["type"] == events.STATUS]
    assert states[0] == "running" and states[-1] == "idle"
    assert next(e for e in out if e["type"] == events.USAGE)["input"] == 100


def test_other_dialogs_are_refused_not_left_hanging():
    written: list[dict] = []
    proc = PiProcess(
        SessionSpec("pi", Path("/w"), "m", "http://x", "k"), lambda e: None, ["pi"]
    )
    proc._write = written.append  # type: ignore[method-assign]
    proc.handle(
        {
            "type": "extension_ui_request",
            "id": "u1",
            "method": "input",
            "title": "A name?",
        }
    )
    assert written == [{"type": "extension_ui_response", "id": "u1", "cancelled": True}]


def test_models_json_points_pi_at_the_engine_with_the_console_credential():
    proc = PiProcess(
        SessionSpec(
            "pi", Path("/w"), "qwen", "http://127.0.0.1:9", "secret", context=65536
        ),
        lambda e: None,
        ["pi"],
    )
    p = proc.models_json()["providers"]["yunshu"]
    assert (
        p["baseUrl"] == "http://127.0.0.1:9/v1"
        and p["apiKey"] == "secret"
        and p["api"] == "openai-completions"
    )
    assert p["models"][0]["id"] == "qwen" and p["models"][0]["contextWindow"] == 65536
    assert MARKER.strip() == "YS_APPROVAL"
