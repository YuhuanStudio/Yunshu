"""Codex (app-server) and DeepSeek Harness (ACP) adapters: recorded protocol messages of real sessions against a Qwen3.5-9B-4bit
engine (codex-cli 0.164.0; dsh 0.3.0-rc.3 acp profile) replayed through ``handle``."""

from __future__ import annotations

import json
from pathlib import Path

from yunshu_console.agent import events
from yunshu_console.agent.adapters.codex import CodexProcess, _change_diff
from yunshu_console.agent.adapters.dsh import DshProcess
from yunshu_console.agent.harness import SessionSpec

FIX = Path(__file__).parent.parent / "fixtures" / "agent"


def spec(harness: str) -> SessionSpec:
    return SessionSpec(
        harness, Path("/work/project"), "qwen", "http://127.0.0.1:1", "k"
    )


def replay(cls, name: str, thread: str | None = None):
    out: list[dict] = []
    written: list[dict] = []
    proc = cls(spec(name), out.append, [name])
    proc._write = written.append  # type: ignore[method-assign]
    if thread is not None:
        proc.thread_id = thread
    for rec in json.loads((FIX / f"{name}_raw.json").read_text()):
        proc.handle(rec)
    return out, written, proc


def test_codex_asks_before_every_command_in_a_real_session():
    recorded = json.loads((FIX / "codex_raw.json").read_text())
    thread = next(
        r["params"]["threadId"]
        for r in recorded
        if "threadId" in (r.get("params") or {})
    )
    out, _written, _ = replay(CodexProcess, "codex", thread)
    asks = [e for e in out if e["type"] == events.APPROVAL]
    assert (
        asks
        and {a["kind"] for a in asks} <= {"edit", "shell"}
        and "shell" in {a["kind"] for a in asks}
    )
    assert all(a["options"] == ["once", "always", "reject"] and a["id"] for a in asks)
    tools = [e for e in out if e["type"] == events.TOOL]
    assert any(t["name"] == "bash" and t["status"] == "done" for t in tools)
    assert (
        "".join(e["delta"] for e in out if e["type"] == events.TEXT)
        .strip()
        .startswith("Fixed")
    )
    assert [e["state"] for e in out if e["type"] == events.STATUS][-1] == "idle"


def test_codex_file_changes_ask_with_the_diff():
    out: list[dict] = []
    proc = CodexProcess(spec("codex"), out.append, ["codex"])
    proc._write = lambda _m: None  # type: ignore[method-assign]
    proc.thread_id = "th"
    change = {
        "path": "/work/project/calc.py",
        "kind": {"type": "update"},
        "diff": "@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a + b\n",
    }
    proc.handle(
        {
            "method": "item/started",
            "params": {
                "threadId": "th",
                "turnId": "t",
                "item": {
                    "type": "fileChange",
                    "id": "i1",
                    "changes": [change],
                    "status": "inProgress",
                },
            },
        }
    )
    proc.handle(
        {
            "id": 3,
            "method": "item/fileChange/requestApproval",
            "params": {
                "threadId": "th",
                "turnId": "t",
                "itemId": "i1",
                "startedAtMs": 1,
            },
        }
    )
    ask = next(e for e in out if e["type"] == events.APPROVAL)
    assert (
        ask["kind"] == "edit"
        and "+    return a + b" in ask["diff"]
        and ask["file"] == "/work/project/calc.py"
    )


def test_codex_answers_map_to_its_decisions():
    out: list[dict] = []
    written: list[dict] = []
    proc = CodexProcess(spec("codex"), out.append, ["codex"])
    proc._write = written.append  # type: ignore[method-assign]
    proc._requests["a1"] = ("rpc-1", "item/fileChange/requestApproval")
    import asyncio

    asyncio.run(proc.answer("a1", "always"))
    assert written == [{"id": "rpc-1", "result": {"decision": "acceptForSession"}}]


def test_a_new_file_diff_is_built_from_its_content():
    d = _change_diff({"path": "a.txt", "kind": {"type": "add"}, "diff": "one\ntwo\n"})
    assert d.splitlines()[:3] == ["--- /dev/null", "+++ a.txt", "@@ -0,0 +1,2 @@"]


def test_dsh_acp_updates_become_text_reasoning_and_tool_rows():
    out, _w, _p = replay(DshProcess, "dsh")
    assert any(e["type"] == events.REASONING for e in out)
    assert "Fixed" in "".join(e["delta"] for e in out if e["type"] == events.TEXT)
    tools = [e for e in out if e["type"] == events.TOOL]
    assert {t["name"] for t in tools} >= {"read", "edit", "bash"}
    assert {t["status"] for t in tools} == {"running", "done"}


def test_dsh_patch_points_dsh_at_the_engine_and_makes_it_the_default_model():
    proc = DshProcess(spec("dsh"), lambda e: None, ["dsh"])
    patch = {p["id"]: p["config"] for p in proc.patch()}
    prov = patch["llm-pi-ai"]["providers"]["yunshu"]
    assert (
        prov["baseURL"] == "http://127.0.0.1:1/v1"
        and prov["api"] == "openai-completions"
    )
    assert patch["agent-default-model"] == {"provider": "yunshu", "model": "qwen"}


def test_acp_permission_requests_pick_the_option_of_the_decision():
    out: list[dict] = []
    written: list[dict] = []
    proc = DshProcess(spec("dsh"), out.append, ["dsh"])
    proc._write = written.append  # type: ignore[method-assign]
    proc.handle(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "session/request_permission",
            "params": {
                "sessionId": "s",
                "toolCall": {
                    "toolCallId": "t1",
                    "title": "bash",
                    "kind": "execute",
                    "rawInput": {"command": "ls"},
                },
                "options": [
                    {"optionId": "ok", "name": "Allow", "kind": "allow_once"},
                    {"optionId": "no", "name": "Deny", "kind": "reject_once"},
                ],
            },
        }
    )
    ask = next(e for e in out if e["type"] == events.APPROVAL)
    assert ask["kind"] == "shell" and ask["detail"] == "ls"
    import asyncio

    asyncio.run(proc.answer(ask["id"], "reject"))
    assert written[-1] == {
        "id": 7,
        "result": {"outcome": {"outcome": "selected", "optionId": "no"}},
    }


def test_codex_and_acp_approvals_name_their_tool_call():
    recorded = json.loads((FIX / "codex_raw.json").read_text())
    thread = next(
        r["params"]["threadId"]
        for r in recorded
        if "threadId" in (r.get("params") or {})
    )
    out, _w, _p = replay(CodexProcess, "codex", thread)
    tools = {e["id"] for e in out if e["type"] == events.TOOL}
    asks = [e for e in out if e["type"] == events.APPROVAL]
    assert asks and all(a["tool"] in tools for a in asks)
    acp: list[dict] = []
    proc = DshProcess(spec("dsh"), acp.append, ["dsh"])
    proc._write = lambda _m: None  # type: ignore[method-assign]
    proc.handle(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "session/request_permission",
            "params": {
                "sessionId": "s",
                "toolCall": {"toolCallId": "call-9", "kind": "edit", "title": "write"},
                "options": [],
            },
        }
    )
    assert next(e for e in acp if e["type"] == events.APPROVAL)["tool"] == "call-9"
