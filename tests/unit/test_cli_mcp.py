"""``yunshu mcp``: servers and sign-ins from a terminal."""

import json
import threading

import httpx
import pytest
from typer.testing import CliRunner

from tests.support.mcp_http import ScriptedMcp, plain_server
from tests.support.oauth_mcp import OAuthMcp
from yunshu_cli import app
from yunshu_cli import mcp as command
from yunshu_engine.mcp_oauth import TokenStore


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("YUNSHU_HOME", str(tmp_path / "state"))
    monkeypatch.delenv("YUNSHU_MCP_CONFIG", raising=False)
    return tmp_path / "state"


@pytest.fixture
def locked():
    s = OAuthMcp()
    yield s
    s.stop()


def run(*args, **kw):
    return CliRunner().invoke(app, list(args), **kw)


def servers(state):
    return json.loads((state / "mcp.json").read_text())["mcpServers"]


def test_add_list_status_remove(state):
    s = ScriptedMcp(plain_server(tools=("a", "b")))
    try:
        assert "yunshu mcp add" in run("mcp", "list").output
        assert run("mcp", "add", "one", s.url).exit_code == 0
        assert servers(state) == {"one": {"transport": "streamable_http", "url": s.url}}
        assert (state / "mcp.json").stat().st_mode & 0o777 == 0o600
        assert "one  streamable_http" in run("mcp", "list").output
        got = json.loads(run("--json", "mcp", "status").output)["servers"]
        assert got == [
            {"name": "one", "state": "connected", "reason": "", "tools": ["a", "b"]}
        ]
        assert run("mcp", "add", "one", s.url).exit_code == 2
        assert run("mcp", "add", "two", "ftp://x").exit_code == 2
        assert run("mcp", "remove", "nobody").exit_code == 2
        assert run("mcp", "remove", "one").exit_code == 0 and servers(state) == {}
    finally:
        s.stop()


def test_the_rest_of_the_file_stays_and_the_old_one_is_kept(state):
    state.mkdir()
    before = {"note": "mine", "servers": {"files": {"command": "uvx", "args": ["x"]}}}
    (state / "mcp.json").write_text(json.dumps(before))
    assert (
        run(
            "mcp", "add", "far", "https://x.example/mcp?key=SECRET", "--scopes", "r w"
        ).exit_code
        == 0
    )
    after = json.loads((state / "mcp.json").read_text())
    assert (
        after["note"] == "mine"
        and after["servers"]["files"] == before["servers"]["files"]
    )
    assert after["servers"]["far"]["auth"] == {"type": "oauth", "scopes": ["r", "w"]}
    assert json.loads((state / "mcp.json.bak").read_text()) == before
    assert "SECRET" not in run("mcp", "list").output
    (state / "mcp.json").write_text("{ // comment")
    assert run("mcp", "add", "x", "https://x.example").exit_code != 0
    assert (state / "mcp.json").read_text() == "{ // comment"


def test_sign_in_with_the_browser_and_out_again(state, locked, monkeypatch):
    def browser(url):
        back = locked.approve(url)
        threading.Thread(target=lambda: httpx.get(back, trust_env=False)).start()
        return True

    monkeypatch.setattr(command.webbrowser, "open", browser)
    run("mcp", "add", "s", locked.url)
    done = run("mcp", "login", "s")
    assert done.exit_code == 0 and "Signed in to s: 1 tools" in done.output, done.output
    made = TokenStore().load("s", locked.url)
    assert made.access_token and made.access_token not in done.output
    assert "signed in" in run("mcp", "list").output
    assert run("mcp", "logout", "s").exit_code == 0
    assert made.refresh_token in locked.revoked
    assert "not signed in" in run("mcp", "logout", "s").output


def test_sign_in_without_a_browser_takes_the_pasted_address_unseen(
    state, locked, monkeypatch
):
    shown = []
    monkeypatch.setattr(
        command.webbrowser, "open", lambda url: pytest.fail("a browser")
    )

    def paste(prompt):
        url = next(w for w in "".join(shown).split() if w.startswith(locked.issuer))
        return locked.approve(url)

    real = command.typer.echo
    monkeypatch.setattr(
        command.typer, "echo", lambda m, **k: (shown.append(f" {m} "), real(m, **k))
    )
    monkeypatch.setattr(command.getpass, "getpass", paste)
    run("mcp", "add", "s", locked.url)
    done = run("mcp", "login", "s", "--no-browser", "--scopes", "read")
    assert done.exit_code == 0, done.output
    assert "code=" not in done.output
    assert TokenStore().load("s", locked.url).scopes == ["read"]


def test_a_wrong_pasted_address_ends_it(state, locked, monkeypatch):
    monkeypatch.setattr(
        command.getpass, "getpass", lambda p: "http://127.0.0.1/callback?state=x&code=y"
    )
    run("mcp", "add", "s", locked.url)
    done = run("mcp", "login", "s", "--no-browser")
    assert done.exit_code == 1 and "Not signed in" in done.output
    assert "/auth/token" not in locked.paths()


def test_what_cannot_sign_in_says_so(state):
    state.mkdir()
    entries = {
        "prog": {"command": "x"},
        "fixed": {
            "url": "https://x.example/mcp",
            "headers": {"Authorization": "Bearer SECRET"},
        },
        "wrong": {"url": 5},
    }
    (state / "mcp.json").write_text(json.dumps({"mcpServers": entries}))
    for name, words in (
        ("prog", "needs no sign-in"),
        ("fixed", "fixed"),
        ("wrong", "url must be"),
        ("no", "No MCP server"),
    ):
        said = run("mcp", "login", name)
        assert (
            said.exit_code == 2 and words in said.output and "SECRET" not in said.output
        )


def test_the_diagnostics_file_holds_nothing_of_it(state, locked, monkeypatch, tmp_path):
    from yunshu_gateway.diagnostics.bundle import write

    monkeypatch.setattr(
        command.webbrowser,
        "open",
        lambda url: (
            threading.Thread(
                target=httpx.get,
                args=(locked.approve(url),),
                kwargs={"trust_env": False},
            ).start()
            or True
        ),
    )
    run("mcp", "add", "s", locked.url)
    assert run("mcp", "login", "s").exit_code == 0
    made = TokenStore().load("s", locked.url)
    path = write(tmp_path / "out.json", host="127.0.0.1", port=9)
    said = json.dumps(json.loads(path.read_bytes()))
    for secret in (made.access_token, made.refresh_token, made.client_id):
        assert secret not in said
