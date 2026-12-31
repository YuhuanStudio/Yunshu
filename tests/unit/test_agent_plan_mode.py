"""Plan mode is held by the agent: which agents offer it, and pi's gate extension itself. What each agent is sent for it
is in ``test_agent_acp``."""

from __future__ import annotations

import json
import subprocess

import pytest

from yunshu_console.agent.adapters import registry
from yunshu_console.agent.adapters.acp_agents import GATE
from yunshu_console.agent.harness import HarnessError
from yunshu_console.agent.manager import AgentManager


def test_only_agents_with_an_enforced_plan_mode_offer_it():
    assert {name: a.modes for name, a in registry().items()} == {
        "opencode": ("build", "plan"),
        "codex": ("build", "plan"),
        "pi": ("build", "plan"),
        "qwen": ("build", "plan"),
        "gemini": ("build", "plan"),
        "goose": ("build",),
        "claude": ("build",),
        "kimi": ("build",),
        "vibe": ("build",),
    }


async def test_a_harness_without_a_plan_mode_never_starts_in_one(tmp_path, monkeypatch):
    monkeypatch.setenv("YUNSHU_AGENT_ROOTS", str(tmp_path))
    mgr = AgentManager(registry())
    with pytest.raises(HarnessError, match="no plan mode"):
        await mgr.create(
            {
                "harness": "vibe",
                "project": str(tmp_path),
                "model": "m",
                "engine_url": "http://127.0.0.1:1",
                "mode": "plan",
            }
        )
    assert not mgr.sessions


def test_the_pi_gate_offers_and_allows_only_reading_in_plan_mode(tmp_path):
    """The extension itself, run by node with a stand-in for pi's API."""
    driver = tmp_path / "drive.mjs"
    driver.write_text(
        f"""
import gate from {json.dumps(GATE.as_uri())};
process.env.YS_PI_MODE = "plan";
const on = {{}}, commands = {{}};
let active = ["read", "bash", "edit", "write"];
const pi = {{
  on: (n, f) => (on[n] = f), registerCommand: (n, c) => (commands[n] = c),
  getActiveTools: () => active, setActiveTools: (t) => (active = [...t]),
}};
gate(pi);
const ctx = {{ hasUI: true, ui: {{ notify: () => {{}}, select: async () => "once" }} }};
const call = async (toolName) => (await on.tool_call({{ toolName, input: {{}} }}, ctx))?.block ?? false;
on.session_start();
const planned = active;
const blocked = {{}};
for (const n of ["write", "edit", "bash", "codemode", "other", "read", "grep"]) blocked[n] = await call(n);
await commands["yunshu-mode"].handler("build", ctx);
const built = active, afterwards = await call("write");
let asked = 0;
ctx.ui.select = async () => {{ asked++; return "reject"; }};
const mcp = await call("mcp__yunshu__generate_image"), reading = await call("read");
await commands["yunshu-mode"].handler("plan", ctx);
ctx.ui.select = async () => "once";
console.log(JSON.stringify({{ planned, blocked, built, afterwards, mcp, reading, asked, again: await call("write") }}));
"""
    )
    try:
        done = subprocess.run(
            ["node", str(driver)], capture_output=True, text=True, timeout=30
        )
    except FileNotFoundError:
        pytest.skip("node is not installed")
    assert done.returncode == 0, done.stderr
    got = json.loads(done.stdout)
    assert got["planned"] == ["read", "grep", "find", "ls"]
    assert got["blocked"] == {
        "write": True,
        "edit": True,
        "bash": True,
        "codemode": True,
        "other": True,
        "read": False,
        "grep": False,
    }
    assert got["built"] == ["read", "bash", "edit", "write"]
    # an unknown tool (an MCP server's) is asked about while building, a reading one is not
    assert got["mcp"] is True and got["reading"] is False and got["asked"] == 1
    assert got["afterwards"] is False and got["again"] is True
