"""``yunshu keys`` writes the key file the server reads, and ``--set`` cannot move the state directory."""

import json

import pytest
from typer.testing import CliRunner

from yunshu_cli import app
from yunshu_gateway.security.key_store import KeyStore


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("YUNSHU_HOME", str(tmp_path / "state"))
    return tmp_path / "state"


def run(*args):
    return CliRunner().invoke(app, list(args))


def test_create_list_revoke(state):
    server = KeyStore()  # a running server's table, read before the command
    made = run("--json", "keys", "create", "laptop", "--scope", "admin")
    assert made.exit_code == 0, made.output
    secret = json.loads(made.output)["secret"]
    assert secret not in (state / "keys.json").read_text()
    listed = run("keys", "list")
    assert "laptop" in listed.output and secret not in listed.output
    server.create("phone")  # its own change keeps the one made by the command
    assert {r["name"] for r in KeyStore().list_keys()} == {"laptop", "phone"}
    assert (state / "keys.json.lock").exists()
    assert run("keys", "revoke", "laptop").exit_code == 0
    assert [r["name"] for r in KeyStore().list_keys()] == ["phone"]
    assert run("keys", "revoke", "nobody").exit_code == 2
    assert run("keys", "create", "x", "--scope", "root").exit_code == 2


def test_create_a_background_key(state):
    made = json.loads(run("--json", "keys", "create", "worker", "--background").output)
    assert made["class"] == "background"
    assert KeyStore().authenticate(made["secret"]).background
    run("keys", "create", "phone")
    lines = run("keys", "list").output.splitlines()
    assert ["(background)" in line for line in lines] == [
        "worker" in line for line in lines
    ]


def test_set_refuses_an_environment_only_setting(state):
    import typer

    from yunshu_cli.serve import _flag_overrides
    from yunshu_engine import settings

    with pytest.raises(typer.Exit) as err:
        _flag_overrides(
            model=None,
            models_dir=None,
            config=None,
            uds=None,
            set_=["HOME=/elsewhere"],
            flags={},
        )
    assert err.value.exit_code == 2
    with pytest.raises(settings.SettingError, match="environment only"):
        settings.set_override("YUNSHU_HOME", "/elsewhere")


def test_root_on_another_users_home_is_refused(monkeypatch, tmp_path):
    import os

    import pytest
    import typer

    from yunshu_cli import keys

    monkeypatch.setattr(os, "geteuid", lambda: 0)
    with pytest.raises((typer.Exit, SystemExit)):
        keys._refuse_root_on_another_home(tmp_path / "state" / "keys.json")
    monkeypatch.setattr(os, "geteuid", lambda: 501)
    keys._refuse_root_on_another_home(tmp_path / "state" / "keys.json")
