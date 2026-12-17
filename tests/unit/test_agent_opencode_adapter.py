"""opencode adapter: the recorded event stream (tests/fixtures/agent/opencode_events.json, captured from
``opencode serve`` 1.18.34 driving the scripted fake engine) maps to the normalized events."""

from __future__ import annotations

import json
from pathlib import Path

from yunshu_console.agent import events
from yunshu_console.agent.adapters.opencode import OpenCodeProcess, tool_diff
from yunshu_console.agent.harness import SessionSpec

FIXTURE = Path(__file__).parent.parent / "fixtures" / "agent" / "opencode_events.json"


def replay(auto_edits: bool = False) -> tuple[list[dict], OpenCodeProcess]:
    out: list[dict] = []
    spec = SessionSpec(
        "opencode",
        Path("/work/project"),
        "fake-agent-model",
        "http://127.0.0.1:1",
        "k",
        auto_approve_edits=auto_edits,
    )
    proc = OpenCodeProcess(spec, out.append, ["opencode"])
    recorded = json.loads(FIXTURE.read_text())
    proc.session_id = recorded[0]["properties"]["sessionID"]
    for ev in recorded:
        proc.handle(ev)
    return out, proc


def test_text_and_reasoning_stream_as_deltas_per_part():
    out, _ = replay()
    text = [e for e in out if e["type"] == events.TEXT]
    reasoning = [e for e in out if e["type"] == events.REASONING]
    assert "".join(e["delta"] for e in text).startswith("I will create hello.txt.")
    assert reasoning and all(e["id"] for e in reasoning)
    assert len({e["id"] for e in text}) >= 2  # one part per model step, stable ids


def test_the_user_message_is_never_echoed_back_as_agent_text():
    out, _ = replay()
    assert not any("create hello.txt then show it" in e.get("delta", "") for e in out)


def test_an_edit_asks_first_and_carries_its_diff():
    out, _ = replay()
    ask = next(e for e in out if e["type"] == events.APPROVAL)
    assert ask["kind"] == "edit" and ask["options"] == ["once", "always", "reject"]
    assert "+hello from the fake model" in ask["diff"]
    assert ask["file"] == "/work/project/hello.txt"
    done = next(e for e in out if e["type"] == events.APPROVAL_DONE)
    assert done["id"] == ask["id"] and done["decision"] == "once"
    # a status change tells every device the agent is waiting
    assert {"type": "status", "state": "waiting_approval"} in out


def test_a_tool_call_runs_then_finishes_with_the_diff_and_output():
    out, _ = replay()
    calls = [e for e in out if e["type"] == events.TOOL and e["name"] == "write"]
    assert [c["status"] for c in calls] == ["running", "done"]
    done = calls[-1]
    assert done["output"] == "Wrote file successfully."
    assert done["file"] == "hello.txt" and "+hello from the fake model" in done["diff"]


def test_status_follows_busy_and_idle_and_usage_is_reported():
    out, _ = replay()
    states = [e["state"] for e in out if e["type"] == events.STATUS]
    assert states[0] == "running" and states[-1] == "idle"
    usage = next(e for e in out if e["type"] == events.USAGE)
    assert usage["input"] == 100 and usage["output"] == 20


def test_events_of_other_sessions_are_ignored():
    out, proc = replay()
    n = len(out)
    proc.handle(
        {
            "type": "message.part.delta",
            "properties": {
                "sessionID": "ses_other",
                "partID": "p",
                "field": "text",
                "delta": "x",
            },
        }
    )
    assert len(out) == n


def test_an_auto_approved_edit_still_shows_what_it_changed():
    assert tool_diff("write", {"filePath": "a.txt", "content": "hi\n"}).splitlines()[
        :3
    ] == ["--- /dev/null", "+++ a.txt", "@@ -0,0 +1 @@"]
    assert "-old" in tool_diff(
        "edit", {"filePath": "a.txt", "oldString": "old\n", "newString": "new\n"}
    )


def test_config_asks_for_edits_and_always_for_shell():
    _, proc = replay()
    cfg = proc.config()
    assert cfg["permission"] == {"edit": "ask", "bash": "ask", "webfetch": "ask"}
    assert cfg["model"] == "yunshu/fake-agent-model"
    assert cfg["provider"]["yunshu"]["options"]["baseURL"] == "http://127.0.0.1:1/v1"
    _, relaxed = replay(auto_edits=True)
    assert (
        relaxed.config()["permission"]["edit"] == "allow"
        and relaxed.config()["permission"]["bash"] == "ask"
    )


def test_a_replacement_without_trailing_newlines_still_diffs_line_by_line():
    from yunshu_console.agent.adapters.opencode import unified_replace

    diff = unified_replace("a.py", "    return a - b", "    return a + b")
    assert diff.splitlines()[-2:] == ["-    return a - b", "+    return a + b"]


def test_an_approval_names_the_tool_call_it_is_for():
    out, _ = replay()
    asks = [e for e in out if e["type"] == events.APPROVAL]
    tools = {e["id"] for e in out if e["type"] == events.TOOL}
    assert asks and all(a["tool"] in tools for a in asks)
