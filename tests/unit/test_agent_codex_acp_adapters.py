"""DeepSeek Harness (ACP): recorded protocol messages of a real session against a Qwen3.5-9B-4bit engine (dsh 0.3.0-rc.3,
acp profile) replayed through the adapter. dsh is not offered (see its table entry); the entry is kept working."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from yunshu_console.agent import events
from yunshu_console.agent.adapters import dsh
from yunshu_console.agent.adapters.acp import AcpProcess
from yunshu_console.agent.adapters.acp_agents import AGENTS
from yunshu_console.agent.harness import SessionSpec

FIX = Path(__file__).parent.parent / "fixtures" / "agent"


def spec(harness: str) -> SessionSpec:
    return SessionSpec(
        harness, Path("/work/project"), "qwen", "http://127.0.0.1:1", "k"
    )


DSH = next(a for a in AGENTS if a.name == "dsh")


def dsh_process(out):
    process = AcpProcess(spec("dsh"), out.append, ["dsh"], DSH)
    process._turn = True  # a request counts only during a turn
    return process


async def permission(proc, out, call, decision):
    """One permission request through the adapter, answered; the option id it sends back."""
    options = [("allow_once", "ok"), ("reject_once", "no")]
    waiting = asyncio.create_task(proc._permission(call, options))
    await asyncio.sleep(0)
    ask = next(e for e in out if e["type"] == events.APPROVAL)
    await proc.answer(ask["id"], decision)
    return ask, await waiting


def test_dsh_acp_updates_become_text_reasoning_and_tool_rows():
    out: list[dict] = []
    proc = dsh_process(out)
    for rec in json.loads((FIX / "dsh_raw.json").read_text()):
        if rec.get("method") == "session/update":
            proc._update(rec["params"]["update"])
    assert any(e["type"] == events.REASONING for e in out)
    assert "Fixed" in "".join(e["delta"] for e in out if e["type"] == events.TEXT)
    tools = [e for e in out if e["type"] == events.TOOL]
    assert {t["name"] for t in tools} >= {"read", "edit", "bash"}
    assert {t["status"] for t in tools} == {"running", "done"}


def test_dsh_patch_points_dsh_at_the_engine_and_makes_it_the_default_model():
    patch = {p["id"]: p["config"] for p in dsh.patch(spec("dsh"))}
    prov = patch["llm-pi-ai"]["providers"]["yunshu"]
    assert (
        prov["baseURL"] == "http://127.0.0.1:1/v1"
        and prov["api"] == "openai-completions"
    )
    assert patch["agent-default-model"] == {"provider": "yunshu", "model": "qwen"}


async def test_acp_permission_requests_pick_the_option_of_the_decision():
    out: list[dict] = []
    call = {
        "toolCallId": "t1",
        "title": "bash",
        "kind": "execute",
        "rawInput": {"command": "ls"},
    }
    ask, chosen = await permission(dsh_process(out), out, call, "reject")
    assert ask["kind"] == "shell" and ask["detail"] == "ls"
    assert chosen == "no"
