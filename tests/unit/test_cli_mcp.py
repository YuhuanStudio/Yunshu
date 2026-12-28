"""``yunshu mcp``: servers and sign-ins from a terminal."""

import json
import os
import select
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from tests.support.mcp_http import ScriptedMcp, plain_server
from tests.support.oauth_mcp import OAuthMcp
from yunshu_cli import app
from yunshu_cli import mcp as command
from yunshu_engine.mcp_oauth import TokenStore

PYTHON = str(Path(__file__).resolve().parents[2] / "python")


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("YUNSHU_HOME", str(tmp_path / "state"))
    monkeypatch.delenv("YUNSHU_MCP_CONFIG", raising=False)
    for name in ("SSH_CONNECTION", "SSH_TTY"):  # the tests themselves may run over SSH
        monkeypatch.delenv(name, raising=False)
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


class Terminal:
    """`yunshu mcp login` at a terminal of its own, as over SSH."""

    def __init__(self, state, *args, **env):
        import pty

        self.fd, slave = pty.openpty()
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "yunshu_cli", "mcp", "login", "s", *args],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env={**os.environ, "PYTHONPATH": PYTHON, "YUNSHU_HOME": str(state), **env},
        )
        os.close(slave)
        self.seen = ""

    def until(self, words: str, seconds=60.0) -> str:
        end = time.time() + seconds
        while words not in self.seen:
            assert time.time() < end, self.seen
            if select.select([self.fd], [], [], 0.2)[0]:
                try:
                    self.seen += os.read(self.fd, 65536).decode()
                except OSError:
                    break
        assert words in self.seen, self.seen
        return self.seen

    def link(self, locked) -> str:
        self.until("paste it here")
        return next(w for w in self.seen.split() if w.startswith(locked.issuer))

    def paste(self, text: str) -> None:
        data = text.encode() + b"\n"
        while data:
            data = data[os.write(self.fd, data[:512]) :]

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        os.close(self.fd)


@pytest.fixture
def ssh(state, locked):
    run("mcp", "add", "s", locked.url)
    t = Terminal(state, SSH_CONNECTION="192.0.2.1 1 192.0.2.2 22")
    yield t
    t.close()


def test_over_ssh_the_link_is_shown_and_a_long_pasted_address_signs_in_unseen(
    ssh, state, locked
):
    back = locked.approve(ssh.link(locked)) + "&extra=" + "x" * 3000
    assert "that opened" not in ssh.seen
    ssh.paste("http://127.0.0.1/callback?state=wrong&code=y")  # may be tried again
    ssh.until("Paste it again")
    ssh.paste(back)
    ssh.until("Signed in to s: 1 tools")
    assert ssh.proc.wait(20) == 0
    assert "code=" not in ssh.seen and "xxxx" not in ssh.seen
    assert TokenStore().load("s", locked.url).access_token


def test_at_a_terminal_the_browser_of_this_mac_may_come_back_too(ssh, locked):
    httpx.get(locked.approve(ssh.link(locked)), trust_env=False)
    ssh.until("Signed in to s: 1 tools")  # nobody pressed a key
    assert ssh.proc.wait(20) == 0


def test_begun_by_one_command_and_finished_by_another(state, locked):
    run("mcp", "add", "s", locked.url)
    begun = run("mcp", "login", "s", "--link", "--scopes", "read")
    assert begun.exit_code == 0, begun.output
    url = next(w for w in begun.output.split() if w.startswith(locked.issuer))
    [kept] = (state / "mcp").glob("*.waiting")
    assert kept.stat().st_mode & 0o777 == 0o600
    assert json.loads(kept.read_text())["verifier"] not in begun.output

    def finish(text):
        return run("mcp", "login", "s", "--finish", input=text)

    assert "not the address" in finish(url).output  # the link itself
    assert "does not belong" in finish(locked.approve(url, state="x")).output
    back = locked.approve(url)
    done = finish(back[:60] + "\n" + back[60:] + "\n")  # broken by a terminal
    assert done.exit_code == 0 and "1 tools" in done.output, done.output
    assert back.split("code=")[1][:6] not in done.output
    assert TokenStore().load("s", locked.url).scopes == ["read"]
    assert not kept.exists()
    again = finish(back)
    assert again.exit_code == 1 and "no sign-in is waiting" in again.output


def test_a_sign_in_put_aside_ends_after_ten_minutes(state, locked):
    run("mcp", "add", "s", locked.url)
    begun = run("mcp", "login", "s", "--link")
    url = next(w for w in begun.output.split() if w.startswith(locked.issuer))
    [kept] = (state / "mcp").glob("*.waiting")
    kept.write_text(json.dumps({**json.loads(kept.read_text()), "until": 1}))
    late = run("mcp", "login", "s", "--finish", input=locked.approve(url))
    assert late.exit_code == 1 and "ten minutes" in late.output
    assert not kept.exists() and "/auth/token" not in locked.paths()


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


def test_backup_of_a_legacy_config_is_private_from_its_first_byte(state):
    import stat

    state.mkdir()
    path = state / "mcp.json"
    path.write_text(json.dumps({"mcpServers": {}, "headers": {"example": "fake"}}))
    path.chmod(0o644)
    assert run("mcp", "add", "s", "https://example.test/mcp").exit_code == 0
    assert stat.S_IMODE(path.with_name(path.name + ".bak").stat().st_mode) == 0o600


def test_diagnostics_exclude_a_waiting_sign_ins_state_verifier_and_secret(
    state, locked, tmp_path
):
    from yunshu_gateway.diagnostics.bundle import write

    locked.methods = ("client_secret_post",)
    assert run("mcp", "add", "s", locked.url).exit_code == 0
    begun = run("--json", "mcp", "login", "s", "--link")
    assert begun.exit_code == 0, begun.output
    pending = json.loads(TokenStore().waiting("s", locked.url).read_text())
    bundle = write(tmp_path / "waiting-bundle.json", host="127.0.0.1", port=9)
    shown = bundle.read_text() + begun.output
    for secret in (
        pending["state"],
        pending["verifier"],
        pending["made"]["client_secret"],
    ):
        assert secret and secret not in bundle.read_text()
    assert (
        pending["verifier"] not in shown
        and pending["made"]["client_secret"] not in shown
    )
