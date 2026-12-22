"""The server's admin token stays on this Mac, passwords in URLs are not echoed, and a cut piped
chat fails (review H34)."""

from __future__ import annotations

import httpx
import pytest
from typer.testing import CliRunner

from yunshu_cli import app, chat_repl, integrations
from yunshu_cli._output import auth_headers
from yunshu_cli.chat_stream import ChatError
from yunshu_common.local_address import is_this_machine


def test_this_machine():
    for url in (
        "http://localhost:8000",
        "http://127.0.0.1",
        "http://[::1]:9",
        "http://0.0.0.0",
    ):
        assert is_this_machine(url), url
    for url in (
        "https://192.0.2.1",
        "http://[2001:db8::1]",
        "http://no-such-host.invalid",
    ):
        assert not is_this_machine(url), url


def test_the_admin_token_is_not_sent_elsewhere(monkeypatch):
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "admin-token")
    assert auth_headers("http://127.0.0.1:8000") == {
        "Authorization": "Bearer admin-token"
    }
    assert auth_headers("https://192.0.2.1") == {}
    assert auth_headers("https://192.0.2.1", "mine") == {"Authorization": "Bearer mine"}
    monkeypatch.setenv("YUNSHU_API_KEY", "client")
    assert auth_headers("https://192.0.2.1") == {"Authorization": "Bearer client"}


@pytest.mark.parametrize(
    "command",
    [["status"], ["chat", "-m", "m"], ["complete", "-m", "m", "hi"], ["model", "ps"]],
)
def test_no_command_sends_it_elsewhere(monkeypatch, command):
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "admin-token")
    sent = []

    def record(*args, **kw):
        sent.append(dict(kw.get("headers") or {}))
        raise httpx.ConnectError("x")

    for verb in ("get", "post", "stream"):
        monkeypatch.setattr(httpx, verb, record)
    r = CliRunner().invoke(
        app, [*command, "--url", "https://u:hunter2@192.0.2.1"], input="q"
    )
    assert "admin-token" not in str(sent)
    assert "hunter2" not in r.output, r.output


def test_launch_says_a_key_is_needed_and_refuses_a_password_in_the_url(monkeypatch):
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "admin-token")
    seen = []

    def get(url, **kw):
        seen.append(dict(kw.get("headers") or {}))
        return httpx.Response(
            200, json={"data": [{"id": "m"}]}, request=httpx.Request("GET", url)
        )

    monkeypatch.setattr(httpx, "get", get)
    for tool in ("claude", "codex", "opencode", "pi"):
        r = CliRunner().invoke(
            integrations.launch_app,
            [tool, "--dry-run", "-u", "https://192.0.2.1"],
        )
        assert r.exit_code == 0 and "admin-token" not in r.output, r.output
        assert "not sent to another machine" in " ".join(r.output.split())
        r = CliRunner().invoke(
            integrations.launch_app,
            [tool, "--dry-run", "-u", "https://u:hunter2@192.0.2.1"],
        )
        assert r.exit_code == 2 and "hunter2" not in r.output, r.output
    assert "admin-token" not in str(seen)


def test_config_set_masks_a_password_in_a_url(tmp_path):
    r = CliRunner().invoke(
        app,
        [
            "config",
            "set",
            "gateway_url",
            "http://u:hunter2@h:1",
            "-c",
            str(tmp_path / "c.toml"),
        ],
    )
    assert r.exit_code == 0 and "hunter2" not in r.output and "***@h:1" in r.output


@pytest.mark.parametrize("partial", ["half", ""])
def test_a_piped_chat_that_loses_the_answer_fails(monkeypatch, partial):
    def stream(url, payload, turn):
        if partial:
            turn.content += partial
            yield "content", partial
        raise ChatError("the connection was lost")

    monkeypatch.setattr(chat_repl, "stream_turn", stream)
    r = CliRunner().invoke(app, ["chat", "-m", "m"], input="q\n")
    assert r.exit_code == 1, r.output
    assert partial in r.output
