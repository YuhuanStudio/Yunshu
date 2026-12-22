"""``YUNSHU_HOME`` moves the whole state directory: a second instance writes nothing into the user's."""

from pathlib import Path

import pytest

from yunshu_common import keys
from yunshu_engine import paths, settings
from yunshu_gateway.security.key_store import KeyStore


def test_keys_and_tokens_follow_yunshu_home(tmp_path, monkeypatch):
    user, other = tmp_path / "user", tmp_path / "other"
    monkeypatch.setenv("HOME", str(user))
    monkeypatch.setenv("YUNSHU_HOME", str(other))
    assert paths.home() == other
    assert keys.default_path() == other / "keys.json"
    assert keys.console_token_path() == other / "console-engine-token"
    assert settings.state_dir() == other  # where the config file is
    KeyStore().create("a")
    assert (other / "keys.json").exists()
    assert not (user / ".yunshu").exists()


def test_without_it_the_state_is_under_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("YUNSHU_HOME", raising=False)
    assert keys.default_path() == Path(tmp_path) / ".yunshu" / "keys.json"


def test_a_config_file_cannot_move_the_state_and_says_so(tmp_path, monkeypatch, caplog):
    monkeypatch.delenv("YUNSHU_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    config = tmp_path / "c.toml"
    config.write_text('home = "/elsewhere"\n')
    with caplog.at_level("WARNING"):
        assert "YUNSHU_HOME" not in settings.load_config_file(config)
    assert "environment only" in caplog.text
    monkeypatch.setenv("YUNSHU_CONFIG", str(config))
    assert paths.home() == tmp_path / ".yunshu"
    with pytest.raises(settings.SettingError, match="environment only"):
        settings.write_config_values({"YUNSHU_HOME": "/elsewhere"}, config)


def test_the_console_cannot_set_it_and_the_service_job_gets_it(monkeypatch):
    from yunshu_cli import service
    from yunshu_gateway.routers import admin_settings

    assert "environment only" in admin_settings._READ_ONLY["YUNSHU_HOME"]
    monkeypatch.setenv("YUNSHU_HOME", "/state")
    plist = service.build_plist(["yunshu"])
    assert plist["EnvironmentVariables"]["YUNSHU_HOME"] == "/state"
