"""``YUNSHU_HOME`` moves the whole state directory: a second instance writes nothing into the user's."""

from pathlib import Path

from yunshu_common import engine_record, keys
from yunshu_engine import paths, settings
from yunshu_gateway.security.key_store import KeyStore


def test_keys_and_tokens_follow_yunshu_home(tmp_path, monkeypatch):
    user, other = tmp_path / "user", tmp_path / "other"
    monkeypatch.setenv("HOME", str(user))
    monkeypatch.setenv("YUNSHU_HOME", str(other))
    assert paths.home() == other
    assert keys.default_path() == other / "keys.json"
    assert keys.console_token_path() == other / "console-engine-token"
    assert settings._state_dir() == other  # where the config file is
    KeyStore().create("a")
    engine_record.write(8000)
    assert (other / "keys.json").exists() and engine_record.port() == 8000
    assert not (user / ".yunshu").exists()


def test_without_it_the_state_is_under_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("YUNSHU_HOME", raising=False)
    assert keys.default_path() == Path(tmp_path) / ".yunshu" / "keys.json"
