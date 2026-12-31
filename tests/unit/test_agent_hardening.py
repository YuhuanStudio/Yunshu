"""Limits of the agent backend, proven with the stand-in agent: what goes without asking, when a request counts, and what
an agent cannot make the console do."""

from __future__ import annotations

import asyncio
import os

import pytest

from tests.unit.test_agent_acp import asks, make, said, turn, until  # noqa: F401
from yunshu_console.agent import events, manager, orphans, workspace
from yunshu_console.agent.adapters import media
from yunshu_console.agent.adapters.acp import _plain_file
from yunshu_console.agent.adapters.acp_agents import goose, goose_plugins
from yunshu_console.agent.harness import HarnessError, SessionSpec, search_path
from yunshu_console.agent.manager import AgentManager


async def test_an_edit_of_several_files_goes_unasked_only_when_all_are_plain(make):
    mgr, s = await make(auto_approve_edits=True)
    project = make.project
    assert not asks(await turn(mgr, s, f"patch {project}/a.txt {project}/b.txt"))
    for second in (f"{project}/.git/hooks/pre-commit", "/etc/hosts"):
        evs = await turn(mgr, s, f"patch {project}/a.txt {second}", "reject")
        # and the person sees every file of it
        assert (
            second in asks(evs)[0]["diff"]
            and f"{project}/a.txt" in asks(evs)[0]["diff"]
        )
    await mgr.shutdown()


def test_path_forms_that_mean_another_file_are_not_plain(tmp_path):
    project = tmp_path / "project"
    (project / "src").mkdir(parents=True)
    (tmp_path / "other" / "deep").mkdir(parents=True)
    (project / "link").symlink_to(tmp_path / "other" / "deep")
    assert _plain_file(project, "src/a.txt")
    for path in (
        "~/a.txt",
        "@/etc/hosts",
        "file:///etc/hosts",
        "link/../a.txt",  # the system follows the link first
        "OpenCode.json",
        "a\0b",
    ):
        assert not _plain_file(project, path), path


async def test_no_file_or_terminal_of_the_console_is_served_to_an_agent(make):
    mgr, s = await make()
    # the SDK answers ``terminal/create`` with nothing, and no program is started
    assert said(await turn(mgr, s, "reach")) == "-32601 -32601 None"
    await mgr.shutdown()


@pytest.mark.parametrize("word", ["leave", "leave-and-die"])
async def test_a_request_the_turn_left_open_is_withdrawn(make, word):
    mgr, s = await make()
    await mgr.send(s, word)
    await until(lambda: s.state in ("idle", "error"))
    await until(lambda: not s.pending)
    assert not s.pending
    await mgr.shutdown()


async def test_a_request_outside_a_turn_is_cancelled_and_asks_nobody(make):
    mgr, s = await make(auto_approve_edits=True)
    await mgr.send(s, "late")
    await until(lambda: any(m.get("id") == "late" for m in make.wire()))
    answer = next(m for m in make.wire() if m.get("id") == "late")
    assert answer["result"]["outcome"] == {"outcome": "cancelled"}
    assert not asks(s.log) and s.state == "idle"
    await mgr.shutdown()


async def test_a_new_message_waits_until_the_stopped_one_has_ended(make):
    mgr, s = await make()
    await mgr.send(s, "deaf")
    await until(lambda: s.pending)
    await mgr.cancel(s)
    with pytest.raises(HarnessError, match="still stopping"):
        await mgr.send(s, "hello")
    await mgr.shutdown()


async def test_a_message_stopped_before_it_left_is_never_sent(make):
    mgr, s = await make()
    await mgr.send(s, "hello")
    await mgr.cancel(s)
    await asyncio.sleep(0.2)
    assert not [m for m in make.wire() if m.get("method") == "session/prompt"]
    assert s.state == "cancelled" and not said(s.log)
    await mgr.shutdown()


async def test_stopping_a_closed_session_does_not_reopen_it(make):
    mgr, s = await make()
    await mgr.close(s)
    await mgr.cancel(s)
    assert s.state == "closed"


def test_programs_are_never_looked_up_relative_to_the_project(monkeypatch):
    monkeypatch.setenv("PATH", os.pathsep.join([".", "node_modules/.bin", "/usr/bin"]))
    monkeypatch.setenv("SHELL", "/bin/false")
    search_path.cache_clear()
    try:
        assert all(os.path.isabs(p) for p in search_path().split(os.pathsep))
    finally:
        search_path.cache_clear()


async def test_a_session_closed_while_its_agent_starts_leaves_nothing_running(
    make, monkeypatch
):
    started: list[asyncio.subprocess.Process] = []
    real = asyncio.create_subprocess_exec

    async def slow(*argv, **kwargs):
        for session in list(managers[0].sessions.values()):
            await managers[0].close(session)
        started.append(await real(*argv, **kwargs))
        return started[-1]

    managers: list = []
    init = AgentManager.__init__

    def keep(self, adapters):
        init(self, adapters)
        managers.append(self)

    monkeypatch.setattr(AgentManager, "__init__", keep)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", slow)
    with pytest.raises(HarnessError, match="closed"):
        await make()
    await until(lambda: started[0].returncode is not None)
    assert not managers[0].sessions


async def test_an_agent_that_stops_answering_ends_the_session(make):
    mgr, s = await make()
    await mgr.send(s, "hang-up")
    await until(lambda: s.state == "error")
    assert "stopped answering" in s.error
    await mgr.shutdown()


def test_a_plugin_added_during_a_goose_session_stops_it(tmp_path):
    spec = SessionSpec(
        "goose", tmp_path / "p", "m", "http://127.0.0.1:1", home=tmp_path / "h"
    )
    (spec.project / ".agents" / "plugins" / "first").mkdir(parents=True)
    goose(spec, spec.private_home)
    assert goose_plugins(spec) is None
    (spec.project / ".agents" / "plugins" / "second").mkdir()
    assert "second" in goose_plugins(spec)


def test_sessions_do_not_share_a_folder(tmp_path):
    specs = [
        SessionSpec("qwen", tmp_path, "m", "http://127.0.0.1:1", home=tmp_path)
        for _ in range(2)
    ]
    assert specs[0].private_home != specs[1].private_home


def test_a_file_is_read_only_when_its_name_says_what_the_link_says(tmp_path):
    (tmp_path / "secrets.env").write_text("KEY=1")
    (tmp_path / "shot.png").write_bytes(b"png")
    kept = media.Kept((tmp_path,))

    def link(name):
        uri = (tmp_path / name).as_uri()
        return kept.item(
            {"type": "resource_link", "uri": uri, "mimeType": "image/png", "name": name}
        )

    assert "data" not in link("secrets.env") and link("secrets.env")["kind"] == "file"
    assert link("shot.png")["data"]


def test_odd_names_are_refused_or_tidied_without_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("YUNSHU_AGENT_ROOTS", str(tmp_path))
    with pytest.raises(workspace.WorkspaceError):
        workspace.resolve_project("a\0b")
    for name in ("a\0b.txt", "é" * 200 + ".txt"):
        kept = media.attachment({"name": name, "data": ""})[0]
        assert media.place(tmp_path, kept, b"x").read_bytes() == b"x"


def test_a_session_log_is_bounded_in_size_and_keeps_its_numbering(monkeypatch):
    monkeypatch.setattr(manager, "MAX_LOG_BYTES", 10_000)
    session = manager.Session("s", None)
    for _ in range(50):
        session.emit(events.text("m1", "x" * 1000))
    assert len(session.log) < 12 and session.log_bytes <= 10_000
    assert session.log[-1]["seq"] == 50


async def test_the_engine_credential_is_left_out_of_error_texts(make):
    mgr, s = await make(api_key="ys-secret-key-123")
    await mgr.send(s, "complain ys-secret-key-123")
    await until(lambda: s.error)
    assert "ys-secret-key-123" not in s.error and "[key]" in s.error
    await mgr.shutdown()


async def test_nothing_of_a_session_stays_on_disk(make, tmp_path):
    mgr, closed = await make()
    home = closed.spec.private_home
    assert home.is_dir()
    await mgr.close(closed)
    assert not home.exists()
    mgr, gone = await make()
    home = gone.spec.private_home
    await mgr.send(gone, "exit")
    await until(lambda: not home.exists())
    await mgr.shutdown()


def test_the_next_start_removes_the_folders_of_a_console_that_is_gone(tmp_path):
    gone = tmp_path / "pi" / "999999-0123456789ab"
    kept = tmp_path / "pi" / "home"
    for folder in (gone, kept):
        folder.mkdir(parents=True)
    orphans.sweep(tmp_path / "running.json")
    assert not gone.exists() and kept.exists()
