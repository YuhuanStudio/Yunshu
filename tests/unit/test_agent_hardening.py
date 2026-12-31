"""Limits of the agent backend, proven with the stand-in agent: what goes without asking, when a request counts, and what
an agent cannot make the console do."""

from __future__ import annotations

from tests.unit.test_agent_acp import asks, make, said, turn  # noqa: F401
from yunshu_console.agent.adapters.acp import _plain_file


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
