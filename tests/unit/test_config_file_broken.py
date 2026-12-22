"""A config file that is not TOML: a command says so in one line, a running server keeps its settings."""

import json
import os
import subprocess
import sys

import pytest

from yunshu_engine import settings


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.delenv("YUNSHU_CONFIG", raising=False)
    monkeypatch.delenv("YUNSHU_DRAIN_TIMEOUT", raising=False)
    monkeypatch.setattr(settings, "_overrides", {})
    monkeypatch.setattr(settings, "_file_values", None)
    monkeypatch.setattr(settings, "_file_path_loaded", None)
    monkeypatch.setattr(settings, "_file_checked", None)
    clock = [0.0]
    monkeypatch.setattr(settings, "_now", lambda: clock[0])
    path = settings.user_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    def write(text):
        path.write_text(text)
        clock[0] += 10
        os.utime(path, (clock[0], clock[0]))

    return write


def test_a_running_server_keeps_its_settings_while_the_file_is_broken(config, caplog):
    config("drain_timeout = 45\n")
    assert settings.get("YUNSHU_DRAIN_TIMEOUT") == 45
    config("drain_timeout = [\n")
    for _ in range(3):
        assert settings.get("YUNSHU_DRAIN_TIMEOUT") == 45
    assert sum("Cannot read" in r.getMessage() for r in caplog.records) == 1
    config("drain_timeout = 50\n")
    assert settings.get("YUNSHU_DRAIN_TIMEOUT") == 50


def test_a_first_read_and_another_file_are_errors_every_time(
    config, tmp_path, monkeypatch
):
    config("drain_timeout = [\n")
    for _ in range(2):
        with pytest.raises(
            settings.ConfigFileError, match="Cannot read .*config.*toml"
        ):
            settings.get("YUNSHU_DRAIN_TIMEOUT")
    config("drain_timeout = 45\n")
    assert settings.get("YUNSHU_DRAIN_TIMEOUT") == 45
    other = tmp_path / "other.toml"
    other.write_text("drain_timeout = [\n")
    monkeypatch.setenv("YUNSHU_CONFIG", str(other))
    for _ in range(2):
        with pytest.raises(settings.ConfigFileError, match="other.toml"):
            settings.get("YUNSHU_DRAIN_TIMEOUT")


@pytest.mark.parametrize("as_json", [False, True])
def test_a_command_answers_in_one_line(tmp_path, as_json):
    path = tmp_path / ".yunshu" / "config.toml"
    path.parent.mkdir()
    path.write_text("drain_timeout = [\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("YUNSHU_")}
    r = subprocess.run(
        [sys.executable, "-m", "yunshu_cli", *["--json"][: int(as_json)], "status"],
        env={**env, "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 2, r.stderr
    assert "Traceback" not in r.stderr and "TOMLDecodeError" not in r.stderr
    message = json.loads(r.stdout)["error"] if as_json else r.stderr.strip()
    assert message.startswith(f"Cannot read {path}") and "\n" not in message
