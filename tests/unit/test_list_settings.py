"""List settings: a JSON array saved by the old console is read as one (FE-04), and no new one is stored."""

from __future__ import annotations

import pytest

from yunshu_engine import settings


@pytest.fixture(autouse=True)
def _clean():
    yield
    settings.clear_overrides()


def test_a_saved_json_list_is_read_as_its_items():
    settings.set_override("YUNSHU_ALLOWED_HOSTS", '["mac.local","mac2.local"]')
    assert settings.get("YUNSHU_ALLOWED_HOSTS") == ("mac.local", "mac2.local")
    settings.set_override("YUNSHU_ALLOWED_HOSTS", "mac.local, [::1]")
    assert settings.get("YUNSHU_ALLOWED_HOSTS") == ("mac.local", "[::1]")


@pytest.mark.parametrize("bad", ['["a","b"]', '["a"', "a]", '"a"'])
def test_quoting_and_half_brackets_are_not_stored(tmp_path, bad):
    with pytest.raises(settings.SettingError):
        settings.write_config_values(
            {"YUNSHU_ALLOWED_HOSTS": bad}, tmp_path / "config.toml"
        )
    assert not (tmp_path / "config.toml").exists()


def test_an_array_is_stored_comma_separated(tmp_path):
    path = tmp_path / "config.toml"
    settings.write_config_values({"YUNSHU_ALLOWED_HOSTS": ["a", "[::1]"]}, path)
    assert 'YUNSHU_ALLOWED_HOSTS = "a,[::1]"' in path.read_text()
