from types import SimpleNamespace

from yunshu_console.agent import harness, workspace


def test_login_path_is_cached_and_used(monkeypatch, tmp_path):
    binary = tmp_path / "example-agent"
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    calls = []

    def run(*args, **kwargs):
        calls.append(1)
        return SimpleNamespace(stdout=f"noise\n__login_shell_path__{tmp_path}\n")

    monkeypatch.setattr(harness.subprocess, "run", run)
    harness.search_path.cache_clear()
    assert harness.shutil.which("example-agent", path=harness.search_path()) == str(
        binary
    )
    assert harness.search_path() and len(calls) == 1
    harness.search_path.cache_clear()


def test_a_missing_default_root_does_not_open_the_whole_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(workspace.settings, "get", lambda _: ("~/Projects",))
    assert workspace.roots() == []
    (tmp_path / "Projects").mkdir()
    assert workspace.roots() == [(tmp_path / "Projects").resolve()]
    monkeypatch.setattr(
        workspace.settings, "get", lambda _: (str(tmp_path / "custom"),)
    )
    assert workspace.roots() == []
