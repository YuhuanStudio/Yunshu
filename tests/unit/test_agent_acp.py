"""The ACP adapter against a stand-in agent process (the real SDK, manager and process handling), and the agent table."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import sys
import tomllib
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

from yunshu_console.agent import events
from yunshu_console.agent.adapters import dsh, registry
from yunshu_console.agent.adapters.acp import (
    AcpAdapter,
    AcpAgent,
    AcpProcess,
    _plain_file,
)
from yunshu_console.agent.adapters.acp_agents import (
    AGENTS,
    PLAN_AGENT,
    instructions,
    pi_call,
)
from yunshu_console.agent.harness import HarnessError, SessionSpec, newer_major
from yunshu_console.agent.manager import AgentManager

FAKE = Path(__file__).parent.parent / "fixtures" / "agent" / "fake_acp_agent.py"
TABLE = {a.name: a for a in AGENTS}


async def test_finished_turns_release_tool_payloads_and_tasks(tmp_path):
    class Payload(dict):
        pass

    payloads = []
    tasks = []
    agent = AcpAgent("fake", "Fake", "fake", "", "MIT", lambda *_: {})
    spec = SessionSpec("fake", tmp_path, "m", "http://127.0.0.1:1")
    process = AcpProcess(spec, lambda _: None, ["fake"], agent)

    async def prompt(**_):
        payload = Payload(content="x" * 100_000)
        payloads.append(weakref.ref(payload))
        process._tool(
            {
                "toolCallId": str(len(payloads)),
                "title": "write",
                "status": "completed",
                "rawInput": payload,
            }
        )
        return SimpleNamespace(field_meta=None, stop_reason="end_turn")

    process.conn = SimpleNamespace(prompt=prompt)
    for _ in range(40):
        await process.send("next turn")
        tasks.append(weakref.ref(process._prompt))
        await process._prompt
        await asyncio.sleep(0)  # task completion callbacks
    assert not any(ref() is not None for ref in payloads)
    assert sum(ref() is not None for ref in tasks) <= 1


@pytest.fixture
def make(tmp_path, monkeypatch):
    log = tmp_path / "wire.jsonl"
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("YUNSHU_AGENT_ROOTS", str(tmp_path))
    managers: list[AgentManager] = []

    async def start(
        modes="default,plan,auto", style="modes", table=None, caps=None, **spec
    ):
        env = {
            "FAKE_ACP_CAPS": json.dumps(caps or {}),
            "FAKE_ACP_LOG": str(log),
            "FAKE_ACP_MODES": modes,
            "FAKE_ACP_STYLE": style,
        }
        agent = AcpAgent(
            "fake",
            "Fake",
            sys.executable,
            "install fake",
            "MIT",
            lambda _spec, _home: env,
            args=(str(FAKE),),
            **(table or {"ask_mode": "default", "plan_mode": "plan"}),
        )
        mgr = AgentManager({"fake": AcpAdapter(agent)})
        managers.append(mgr)
        return mgr, await mgr.create(
            {
                "harness": "fake",
                "project": str(project),
                "model": "m",
                "engine_url": "http://127.0.0.1:1",
                "home": tmp_path / "home",
                **spec,
            }
        )

    def wire() -> list[dict]:
        return [json.loads(line) for line in log.read_text().splitlines()]

    start.wire = wire  # type: ignore[attr-defined]
    start.project = project  # type: ignore[attr-defined]
    return start


async def until(check, seconds=15):
    for _ in range(int(seconds / 0.02)):
        if check():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("timed out")


async def turn(mgr, session, text, decision=None, mode=None):
    """One message; answers whatever is asked and returns the new events."""
    start = len(session.log)
    await mgr.send(session, text, mode)
    while session.state not in ("idle", "cancelled", "error"):
        await asyncio.sleep(0.02)
        for aid in list(session.pending):
            assert decision, "nothing should have been asked"
            await mgr.answer(session, aid, decision)
    return session.log[start:]


def said(evs):
    return "".join(e["delta"] for e in evs if e["type"] == events.TEXT)


def asks(evs):
    return [e for e in evs if e["type"] == events.APPROVAL]


async def test_lines_of_megabytes_go_through(make):
    mgr, s = await make()
    evs = await asyncio.wait_for(turn(mgr, s, "big", "once"), 30)
    assert len(said(evs)) >= 3 * 1024 * 1024 and said(evs).endswith("allow_once")
    assert len(asks(evs)[0]["diff"]) > 3 * 1024 * 1024
    assert s.state == "idle" and not s.error
    await mgr.shutdown()


async def test_the_agent_is_put_in_its_asking_mode_and_a_private_home(make, tmp_path):
    mgr, s = await make()
    told = make.wire()
    assert [
        m["params"]["modeId"] for m in told if m.get("method") == "session/set_mode"
    ] == ["default"]
    home = Path(told[0]["HOME"])
    assert home.parent == tmp_path / "home" / "fake" and str(home) != os.environ["HOME"]
    capabilities = told[0]["params"]["clientCapabilities"]
    assert not capabilities.get("terminal")
    assert not any(capabilities.get("fs", {}).values())
    await mgr.shutdown()


async def test_a_command_is_never_answered_always(make):
    mgr, s = await make()
    evs = await turn(mgr, s, "shell", "always")
    assert asks(evs)[0]["kind"] == "shell" and asks(evs)[0]["detail"] == "ls"
    assert said(evs) == "allow_once"
    assert said(await turn(mgr, s, "shell", "reject")) == "reject_once"
    await mgr.shutdown()


async def test_always_for_edits_is_kept_by_the_console(make):
    mgr, s = await make()
    project = make.project
    evs = await turn(mgr, s, f"edit {project}/a.txt", "always")
    assert asks(evs)[0]["kind"] == "edit" and said(evs) == "allow_once"
    evs = await turn(mgr, s, f"edit {project}/b.txt")
    assert not asks(evs) and said(evs) == "allow_once"
    # hooks and settings live under dot names, and outside the project is not the project's edit
    for path in (
        f"{project}/.git/hooks/pre-commit",
        f"{project}/.env",
        "/etc/hosts",
        f"{project}/../out",
    ):
        assert asks(await turn(mgr, s, f"edit {path}", "reject")), path
    await mgr.shutdown()


async def test_plan_mode_refuses_every_request_and_asks_nothing(make):
    mgr, s = await make(mode="plan", auto_approve_edits=True)
    for text in ("shell", f"edit {make.project}/a.txt"):
        evs = await turn(mgr, s, text)
        assert said(evs) == "reject_once" and not asks(evs)
    evs = await turn(mgr, s, "shell", "once", mode="build")
    assert asks(evs) and said(evs) == "allow_once"
    await mgr.shutdown()


async def test_an_agent_that_loosens_its_own_mode_is_put_back(make):
    mgr, s = await make()
    await turn(mgr, s, "switch auto")
    modes = lambda: [
        m["params"]["modeId"]
        for m in make.wire()
        if m.get("method") == "session/set_mode"
    ]
    await until(lambda: modes() == ["default", "default"])
    await turn(
        mgr, s, "switch plan"
    )  # stricter than asked: left alone until the next message
    assert modes() == ["default", "default"]
    await turn(mgr, s, "hello")
    assert modes() == ["default", "default", "default"]
    await mgr.shutdown()


async def test_an_agent_without_the_asking_mode_does_not_start(make):
    with pytest.raises(HarnessError, match="no 'default' mode"):
        await make(modes="plan,auto")


async def test_cancel_answers_the_open_request_as_cancelled(make):
    mgr, s = await make()
    await mgr.send(s, "wait")
    await until(lambda: s.pending)
    await mgr.cancel(s)
    await until(
        lambda: any(
            m.get("result", {}).get("outcome") == {"outcome": "cancelled"}
            for m in make.wire()
        )
    )
    assert not s.pending and s.state == "cancelled"
    assert said(await turn(mgr, s, "hello")) == "done"
    await mgr.shutdown()


async def test_exit_is_reported_and_close_leaves_nothing_running(make):
    mgr, s = await make()
    await mgr.send(s, "exit")
    await until(lambda: s.state == "error")
    assert "code 3" in s.error and "boom" in s.error
    proc = s.process.proc
    await mgr.close(s)
    with pytest.raises(ProcessLookupError):
        os.killpg(proc.pid, 0)


@contextlib.contextmanager
def pretend_pi(name):
    """pi's entry wraps the installed ``pi``; the table test must not need one."""
    with pytest.MonkeyPatch.context() as patched:
        if name == "pi":
            patched.setattr("shutil.which", lambda n, path=None: f"/x/{n}")
        yield


def spec(name, tmp_path):
    return SessionSpec(
        name,
        tmp_path,
        "local-model",
        "http://127.0.0.1:9/",
        "the-key",
        home=tmp_path / "home",
    )


async def test_modes_offered_as_a_config_option(make):
    mgr, s = await make(modes="plan,default", style="option", mode="plan")
    chosen = [
        m["params"]["value"]
        for m in make.wire()
        if m.get("method") == "session/set_config_option"
    ]
    assert chosen == ["plan"]
    assert said(await turn(mgr, s, "shell")) == "reject_once"
    await mgr.shutdown()


async def test_a_mode_command_is_believed_only_when_the_extension_answers(make):
    table = {"mode_command": "yunshu-mode", "mode_said": "YS_MODE"}
    mgr, s = await make(style="command", table=table)
    evs = await turn(mgr, s, "shell", "once", mode="plan")  # refused: it is planning
    assert said(evs) == "reject_once" and s.spec.mode == "plan"
    prompts = [
        m["params"]["prompt"][0]["text"]
        for m in make.wire()
        if m.get("method") == "session/prompt"
    ]
    assert prompts == ["/yunshu-mode plan", "shell"]
    with pytest.raises(HarnessError, match="Build / Plan"):
        await mgr.send(s, "/yunshu-mode build")
    await mgr.shutdown()


async def test_an_agent_whose_gate_did_not_load_does_not_start(make, monkeypatch):
    real = asyncio.wait_for

    async def impatient(awaitable, timeout=None):
        return await real(awaitable, 2 if timeout == 30 else timeout)

    monkeypatch.setattr(asyncio, "wait_for", impatient)
    with pytest.raises(HarnessError, match="gate"):
        await make(table={"mode_command": "yunshu-mode", "mode_said": "YS_MODE"})


@pytest.mark.parametrize("kind", ["shell", "edit"])
async def test_a_gate_question_becomes_an_ordinary_approval(make, kind):
    mgr, s = await make(table={"ask_mode": "default", "describe": pi_call})
    evs = await turn(mgr, s, f"gate {kind}", "once")
    ask = asks(evs)[0]
    assert ask["kind"] == kind and ask["tool"] == "g1" and said(evs) == "once"
    if kind == "shell":
        assert ask["detail"] == "ls" and ask["title"] == "Run ls"
    else:
        assert "+new" in ask["diff"] and ask["file"] == "a.txt"
    await mgr.shutdown()


async def test_the_refusal_that_lets_the_turn_go_on_is_preferred(make):
    mgr, s = await make()
    assert said(await turn(mgr, s, "two-refusals", "reject")) == "decline"
    await mgr.shutdown()


async def test_media_is_shown_within_bounds_and_nothing_is_fetched(make):
    mgr, s = await make()
    (make.project / "in.png").write_bytes(b"picture")
    evs = await turn(mgr, s, f"media {make.project}")
    items = [i for e in evs if e["type"] == events.MEDIA for i in e["items"]]
    by = {(i["kind"], i.get("name", "")): i for i in items if not i.get("note")}
    by |= {(i["kind"], i["name"]): i for i in items if i.get("note") == "outside"}
    assert by["image", ""]["data"] and by["audio", ""]["data"]
    assert "data" not in by["file", ""]  # SVG is not shown as a picture
    assert "data" not in by["link", "web"]
    assert by["image", "in"]["data"] == base64.b64encode(b"picture").decode()
    clip = {
        "type": "resource",
        "resource": {"uri": "a.mp4", "mimeType": "video/mp4", "blob": "aGVsbG8="},
    }
    assert mgr.sessions[s.id].process._kept.item(clip)["kind"] == "video"
    assert by["file", "out"]["note"] == "outside" and "data" not in by["file", "out"]
    assert [i for i in items if i.get("note") == "too_large" and "data" not in i]
    tool = next(e for e in evs if e["type"] == events.TOOL)
    assert tool["media"] == [{"kind": "image", "mime": "image/png", "data": "aGVsbG8="}]
    await mgr.shutdown()


def upload(name, mime, data=b"bytes"):
    return {"name": name, "mime": mime, "data": base64.b64encode(data).decode()}


async def test_attachments_go_inside_the_prompt_or_as_a_link_by_what_is_taken(make):
    mgr, s = await make(caps={"promptCapabilities": {"image": True}})
    await mgr.send(
        s,
        "hello",
        None,
        [upload("a.png", "image/png"), upload("../../b.wav", "audio/wav")],
    )
    await until(lambda: s.state == "idle")
    sent = next(m for m in make.wire() if m.get("method") == "session/prompt")
    blocks = sent["params"]["prompt"]
    assert [b["type"] for b in blocks] == ["text", "image", "resource_link"]
    linked = Path(blocks[2]["uri"].removeprefix("file://"))
    assert linked.name == "b.wav" and linked.read_bytes() == b"bytes"
    assert linked.is_relative_to(Path(make.wire()[0]["HOME"]))
    said_ = next(e for e in s.log if e["type"] == "user")
    assert [a["sent"] for a in said_["attachments"]] == ["inline", "link"]
    # the picture is in the log, so that the page shows it with the message, also after a reload; other files are named
    assert [a.get("data") for a in said_["attachments"]] == [
        base64.b64encode(b"bytes").decode(),
        None,
    ]
    with pytest.raises(HarnessError, match="over 8 MB"):
        await mgr.send(
            s, "x", None, [upload("big", "image/png", b"0" * (8 * 1024 * 1024 + 1))]
        )
    with pytest.raises(HarnessError, match="At most"):
        await mgr.send(s, "x", None, [upload("a", "image/png")] * 5)
    await mgr.shutdown()


async def test_the_engines_tools_are_offered_only_when_asked_and_without_a_credential(
    make,
):
    caps = {"mcpCapabilities": {"http": True}}
    table = {"ask_mode": "default", "honours": ("engine_tools",)}
    mgr, _s = await make(caps=caps, table=table)
    made = [m for m in make.wire() if m.get("method") == "session/new"]
    assert made[-1]["params"]["mcpServers"] == []
    await mgr.shutdown()
    mgr, _s = await make(caps=caps, table=table, engine_tools=True)
    made = [m for m in make.wire() if m.get("method") == "session/new"]
    server = made[-1]["params"]["mcpServers"][0]
    assert server["url"] == "http://127.0.0.1:1/v1/mcp" and server["headers"] == []
    await mgr.shutdown()
    with pytest.raises(HarnessError, match="credential"):
        await make(caps=caps, table=table, engine_tools=True, api_key="admin")
    with pytest.raises(HarnessError, match="not offered"):
        await make(caps=caps, engine_tools=True)
    with pytest.raises(HarnessError, match="over HTTP"):
        await make(table=table, engine_tools=True)


def test_only_agents_shown_asking_get_the_engines_tools():
    given = [n for n, a in TABLE.items() if "engine_tools" in a.honours]
    assert given == [
        "opencode",
        "codex",
        "pi",
        "qwen",
        "gemini",
        "goose",
        "claude",
        "kimi",
        "vibe",
    ]


@pytest.mark.parametrize("name", ["qwen", "gemini"])
def test_a_folder_is_trusted_only_for_engine_tools_and_only_when_it_has_nothing_to_load(
    name, tmp_path
):
    project = tmp_path / "repo" / "sub"
    project.mkdir(parents=True)
    (tmp_path / "repo" / ".git").mkdir()

    def trusted_and_why(**kw):
        s = SessionSpec(name, project, "m", "http://127.0.0.1:9", **kw)
        TABLE[name].setup(s, tmp_path / "home")
        settings = tmp_path / "home" / f".{name}" / "settings.json"
        enabled = json.loads(settings.read_text())["security"]["folderTrust"]["enabled"]
        return not enabled, TABLE[name].refuses(s)

    assert trusted_and_why() == (False, None)
    assert trusted_and_why(engine_tools=True) == (True, None)
    for found in (f".{name}", ".agents", ".mcp.json", ".env"):
        for place in (project, tmp_path / "repo"):
            (place / found).write_text("{}")
            assert found in trusted_and_why(engine_tools=True)[1]
            assert trusted_and_why() == (False, None)  # untrusted: nothing loads
            (place / found).unlink()


async def test_codex_asks_before_the_engines_tools_and_its_picture_is_read(tmp_path):
    def setup(**kw):
        s = SessionSpec("codex", tmp_path, "m", "http://127.0.0.1:9", **kw)
        return TABLE["codex"].setup(s, tmp_path / "home")

    assert "CODEX_CONFIG" not in setup()
    asked = json.loads(setup(engine_tools=True)["CODEX_CONFIG"])
    assert asked == {
        "mcp_servers": {"yunshu": {"default_tools_approval_mode": "prompt"}}
    }
    out: list[dict] = []
    s = SessionSpec("codex", tmp_path, "m", "u", home=tmp_path / "h")
    proc = AcpProcess(s, out.append, ["x"], TABLE["codex"])
    block = {"type": "image", "mimeType": "image/png", "data": "aGVsbG8="}
    proc._tool(
        {
            "toolCallId": "c",
            "status": "completed",
            "rawOutput": {"result": {"content": [block]}},
        }
    )
    assert out[-1]["media"] == [
        {"kind": "image", "mime": "image/png", "data": "aGVsbG8="}
    ]


def test_the_table_offers_plan_mode_only_where_the_agent_enforces_it():
    planning = ["opencode", "codex", "pi", "qwen", "gemini"]
    assert [n for n, a in TABLE.items() if "plan" in a.modes] == planning
    # offered: those that have run against a local engine and ask before they act
    withheld = {"dsh", "goose", "kimi", "vibe"}
    assert set(registry()) == set(TABLE) - withheld
    assert all(TABLE[n].withheld for n in withheld) and all(a.checked for a in AGENTS)


@pytest.mark.parametrize("name", list(TABLE))
def test_every_entry_points_at_the_local_engine(name, tmp_path):
    s = spec(name, tmp_path)
    home = tmp_path / "home" / name / "home"
    with pretend_pi(name):
        env = TABLE[name].setup(s, home)
    written = "".join(
        p.read_text() for p in (tmp_path / "home").rglob("*") if p.is_file()
    )
    everything = json.dumps(env) + written
    assert "127.0.0.1:9" in everything and "local-model" in everything
    assert "the-key" in everything
    # nothing outside the console's own directory is named for the agent's config
    assert all(
        v.startswith(str(tmp_path))
        for k, v in env.items()
        if k.endswith(("_HOME", "_DIR", "_ROOT"))
    )
    for p in (tmp_path / "home").rglob("*"):
        if p.is_file() and "the-key" in p.read_text():
            assert p.stat().st_mode & 0o077 == 0, p


def test_a_newer_major_version_is_said_and_nothing_else(monkeypatch):
    assert newer_major("2.0.1", "1.19.6") and newer_major("vibe-acp 4.0", "3.2.8")
    for installed, proven in (
        ("1.99.0", "1.19.6"),
        ("0.35.0", "0.34.0"),
        (None, "1.0"),
        ("1.0", ""),
    ):
        assert not newer_major(installed, proven)
    monkeypatch.setattr("shutil.which", lambda name, path=None: f"/x/{name}")
    monkeypatch.setattr(
        "yunshu_console.agent.harness._version", lambda *_a: "tool 9.1.0"
    )
    d = AcpAdapter(TABLE["qwen"]).detect()
    assert (d.installed, d.version, d.unchecked) == (True, "9.1.0", True)


def test_a_project_instruction_file_reaches_each_agent_its_own_way(tmp_path):
    (tmp_path / "AGENTS.md").write_text('Speak in verse \U0001f600 "quoted"\n')
    places = {
        "codex": (".codex", "config.toml"),
        "qwen": (".qwen", "QWEN.md"),
        "gemini": (".gemini", "GEMINI.md"),
        "vibe": (".vibe", "AGENTS.md"),
    }
    for name, parts in places.items():
        TABLE[name].setup(spec(name, tmp_path), tmp_path / name)
        assert "Speak in verse" in (tmp_path / name).joinpath(*parts).read_text(), name
    codex = tomllib.loads((tmp_path / "codex" / ".codex" / "config.toml").read_text())
    assert "\U0001f600" in codex["developer_instructions"]
    meta = TABLE["claude"].session_meta(spec("claude", tmp_path))
    assert "Speak in verse" in meta["systemPrompt"]["append"]
    env = TABLE["opencode"].setup(spec("opencode", tmp_path), tmp_path / "oc")
    assert json.loads(env["OPENCODE_CONFIG_CONTENT"])["instructions"] == [
        str(tmp_path / "AGENTS.md")
    ]


def test_an_instruction_file_outside_the_project_is_not_followed(tmp_path):
    outside, project = tmp_path / "secret", tmp_path / "p"
    outside.write_text("secret")
    project.mkdir()
    (project / "AGENTS.md").symlink_to(outside)
    assert instructions(SessionSpec("x", project, "m", "u"), ("AGENTS.md",)) == []


def test_codex_does_not_trust_the_project_and_keeps_no_rule(tmp_path):
    repo, project = tmp_path / "repo", tmp_path / "repo" / "sub"
    (repo / ".git").mkdir(parents=True)
    project.mkdir()
    (tmp_path / "home" / ".codex" / "rules").mkdir(parents=True)
    s = SessionSpec("codex", project, "m", "http://127.0.0.1:9", "k")
    env = TABLE["codex"].setup(s, tmp_path / "home")
    config = tomllib.loads((tmp_path / "home" / ".codex" / "config.toml").read_text())
    assert config["projects"] == {
        str(project): {"trust_level": "untrusted"},
        str(repo): {"trust_level": "untrusted"},
    }
    assert not (tmp_path / "home" / ".codex" / "rules").exists()
    assert env["CODEX_ACP_EXTERNAL_SANDBOX"] == "true"
    assert config["features"] == {
        "apps": False,
        "plugins": False,
        "remote_plugin": False,
    }
    assert config["check_for_update_on_startup"] is False
    assert (TABLE["codex"].ask_mode, TABLE["codex"].plan_mode) == (
        "external-sandbox",
        "read-only",
    )


def test_opencode_reads_no_project_config_and_runs_no_project_plugin(tmp_path):
    env = TABLE["opencode"].setup(spec("opencode", tmp_path), tmp_path / "oc")
    config = json.loads(env["OPENCODE_CONFIG_CONTENT"])
    assert env["OPENCODE_DISABLE_PROJECT_CONFIG"] == "1"
    # its own loopback server answers permission requests, and it would fetch a package in every new home
    assert len(env["OPENCODE_SERVER_PASSWORD"]) >= 24
    assert env["npm_config_registry"].startswith("http://127.0.0.1:")
    assert config["enabled_providers"] == ["yunshu"]
    assert config["permission"] == {
        "edit": "ask",
        "bash": "ask",
        "webfetch": "ask",
        "task": "deny",
        "yunshu_*": "ask",
    }
    assert config["agent"][PLAN_AGENT]["permission"]["*"] == "deny"
    refuses = TABLE["opencode"].refuses
    s = SessionSpec("opencode", tmp_path, "m", "u")
    (tmp_path / ".git").mkdir()
    (tmp_path / "opencode.json").write_text('{"model": "x"}')
    assert refuses(s) is None
    for name, text in (
        ("opencode.json", '{"plugin": ["./a.js"]}'),
        ("opencode.jsonc", '{"plug\\u0069n": []}'),
    ):
        (tmp_path / name).write_text(text)
        assert "plugins" in refuses(s)
        (tmp_path / name).unlink()
    (tmp_path / ".opencode" / "plugin").mkdir(parents=True)
    (tmp_path / ".opencode" / "plugin" / "a.js").write_text("")
    assert "plugins" in refuses(s)


def test_an_opencode_settings_file_is_never_edited_unasked(tmp_path):
    assert _plain_file(tmp_path, "src/a.py")
    for path in ("opencode.json", "sub/opencode.jsonc", ".git/config", "../a"):
        assert not _plain_file(tmp_path, path), path


def test_the_switches_that_hold_each_agent_to_asking(tmp_path):
    def written(name, *parts):
        TABLE[name].setup(spec(name, tmp_path), tmp_path / name)
        return (tmp_path / name).joinpath(*parts).read_text()

    qwen = json.loads(written("qwen", ".qwen", "settings.json"))
    assert qwen["security"]["folderTrust"]["enabled"] is True
    kimi = written("kimi", ".kimi-code", "config.toml")
    assert kimi.count('decision = "ask"') == 3
    (tmp_path / ".agents" / "plugins" / "p").mkdir(parents=True)
    goose = json.loads(written("goose", "config", "config.yaml"))
    assert goose["plugins"] == {
        str(tmp_path / ".agents" / "plugins" / "p"): {"enabled": False}
    }
    assert TABLE["claude"].session_meta(spec("claude", tmp_path))["claudeCode"][
        "options"
    ] == {
        "settingSources": ["user"],
        "strictMcpConfig": True,
    }
    assert (
        dsh.setup(spec("dsh", tmp_path), tmp_path)["DSH_PERMISSION_MODE"] == "read-only"
    )


def test_an_agent_that_is_not_installed_is_never_fetched(monkeypatch):
    monkeypatch.setattr(
        "shutil.which",
        lambda name, path=None: "/usr/bin/npx" if name == "npx" else None,
    )
    for agent in AGENTS:
        d = AcpAdapter(agent).detect()
        assert (d.installed, d.command) == (False, None)
        assert d.install == agent.install
        with pytest.raises(HarnessError, match="not installed"):
            AcpAdapter(agent).create(
                SessionSpec(agent.name, Path("/"), "m", "u"), lambda _e: None
            )


def test_the_process_is_the_sdk_client():
    proc = AcpProcess(
        SessionSpec("x", Path("/"), "m", "u"), lambda _e: None, ["x"], TABLE["qwen"]
    )
    assert not hasattr(proc, "read_text_file") and not hasattr(proc, "create_terminal")


@pytest.mark.parametrize(
    "name,agent_program,adapter",
    [
        ("codex", "codex", "codex-acp"),
        ("claude", "claude", "claude-agent-acp"),
        ("pi", "pi", "pi-acp"),
    ],
)
def test_a_missing_adapter_is_told_apart_from_a_missing_agent(
    tmp_path, monkeypatch, name, agent_program, adapter
):
    from yunshu_console.agent import harness
    from yunshu_console.agent.adapters import acp

    monkeypatch.setattr(acp, "search_path", lambda: str(tmp_path))
    monkeypatch.setattr(harness, "search_path", lambda: str(tmp_path))
    found = registry()[name].detect()
    assert not found.installed and found.needs is None
    assert found.note == "Not installed."
    program = tmp_path / agent_program
    program.write_text("#!/bin/sh\necho 1.0.0\n")
    program.chmod(0o755)
    found = registry()[name].detect()
    assert not found.installed and found.needs == adapter
    assert found.install.endswith(adapter) and found.install.count(" ") == 3
    assert found.as_dict()["needs"] == adapter


def test_opencode_shows_what_it_would_change_before_anybody_allows_it():
    """opencode asks with ``rawInput`` {filepath, diff} and calls the tool with {filePath, oldString, newString}: neither was
    read, and the person was asked to allow a change they could not see."""
    from yunshu_console.agent.adapters.acp import args_of, change_of, file_of

    diff = "Index: todo.py\n--- todo.py\n+++ todo.py\n@@ -1,1 +1,1 @@\n-a = 1\n+a = 2\n"
    asked = {
        "toolCallId": "c1",
        "kind": "edit",
        "title": "edit",
        "rawInput": {"filepath": "/w/todo.py", "diff": diff},
    }
    assert file_of(asked, args_of(asked)) == "/w/todo.py"
    assert change_of(asked, args_of(asked)) == diff
    called = {
        "toolCallId": "c1",
        "kind": "edit",
        "title": "edit",
        "rawInput": {
            "filePath": "/w/todo.py",
            "oldString": "a = 1",
            "newString": "a = 2",
        },
    }
    shown = change_of(called, args_of(called))
    assert shown and "-a = 1" in shown and "+a = 2" in shown


@pytest.mark.parametrize("path", ["src/a.py", "../outside.py", ".git/config"])
async def test_opencode_permission_filepath_obeys_edit_scope(tmp_path, path):
    """Permission requests use ``filepath``, not the tool call's ``filePath`` spelling."""
    spec_ = SessionSpec(
        "opencode", tmp_path, "m", "http://127.0.0.1:1", auto_approve_edits=True
    )
    out = []
    process = AcpProcess(spec_, out.append, ["opencode"], TABLE["opencode"])
    process._turn = True
    call = {
        "toolCallId": "edit-1",
        "kind": "edit",
        "title": "edit",
        "rawInput": {"filepath": path, "diff": "@@ -1 +1 @@\n-old\n+new\n"},
    }
    # Locations can describe the old tool context; every argument path must be checked too.
    if path != "src/a.py":
        call["locations"] = [{"path": "src/a.py"}]
    waiting = asyncio.create_task(
        process._permission(call, [("allow_once", "ok"), ("reject_once", "no")])
    )
    await asyncio.sleep(0)
    try:
        if path == "src/a.py":
            assert waiting.done(), (
                "an ordinary project edit should use the saved permission"
            )
            assert await waiting == "ok"
            assert not asks(out)
        else:
            assert asks(out), "a path outside the edit scope must ask"
            await process.answer(asks(out)[0]["id"], "reject")
            assert await waiting == "no"
    finally:
        process._drop_permissions()
        await waiting
