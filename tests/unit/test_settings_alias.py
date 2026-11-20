"""Deprecated setting aliases: old names still read, one warning, shown as a source."""

from __future__ import annotations

import importlib.util
import logging
import os
import time
from pathlib import Path

import pytest
import typer

from yunshu_engine import settings

NEW = "YUNSHU_TESTALIAS_NEW"
OLD = "YUNSHU_TESTALIAS_OLD"
PLAIN = "YUNSHU_TESTALIAS_PLAIN"
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def fake_registry(tmp_path, monkeypatch):
    """Register a fake setting with one alias; restore the real registry after."""
    saved_reg = dict(settings.REGISTRY)
    saved_alias = dict(settings.ALIASES)
    settings._add(
        NEW, "int", 4, "test setting with an alias", "cli", minimum=1, aliases=(OLD,)
    )
    settings._add(PLAIN, "int", 2, "test setting without aliases", "cli")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("YUNSHU_CONFIG", raising=False)
    monkeypatch.delenv(NEW, raising=False)
    monkeypatch.delenv(OLD, raising=False)
    monkeypatch.setattr(settings, "_deprecated_warned", set())
    monkeypatch.setattr(settings, "_conflict_warned", set())
    settings.clear_overrides()
    yield
    settings.clear_overrides()
    settings._invalidate_file_cache()
    settings.REGISTRY.clear()
    settings.REGISTRY.update(saved_reg)
    settings.ALIASES.clear()
    settings.ALIASES.update(saved_alias)


def test_alias_read_from_env_with_source_and_warning(monkeypatch, caplog):
    monkeypatch.setenv(OLD, "9")
    with caplog.at_level(logging.WARNING, logger="yunshu_engine.settings"):
        assert settings.get(NEW) == 9
    assert f"setting {OLD} is deprecated, use {NEW}" in caplog.text
    row = next(r for r in settings.effective() if r["name"] == NEW)
    assert row["value"] == 9
    assert row["source"] == f"env (alias {OLD})"


def test_alias_read_from_config_file(tmp_path, monkeypatch):
    cfg = tmp_path / "yunshu.toml"
    cfg.write_text(f"{OLD} = 6\n")
    monkeypatch.setenv("YUNSHU_CONFIG", str(cfg))
    settings._invalidate_file_cache()
    assert settings.get(NEW) == 6
    row = next(r for r in settings.effective() if r["name"] == NEW)
    assert row["source"] == f"file (alias {OLD})"


def test_alias_via_cli_override(caplog):
    settings.set_override(OLD, 7)
    assert settings.get(NEW) == 7
    row = next(r for r in settings.effective() if r["name"] == NEW)
    assert row["source"] == f"cli (alias {OLD})"


def test_new_name_wins_with_warning(monkeypatch, caplog):
    monkeypatch.setenv(NEW, "3")
    monkeypatch.setenv(OLD, "9")
    with caplog.at_level(logging.WARNING, logger="yunshu_engine.settings"):
        assert settings.get(NEW) == 3
    assert f"setting {OLD} is ignored because {NEW} is also set" in caplog.text
    row = next(r for r in settings.effective() if r["name"] == NEW)
    assert row["source"] == "env"


def test_warning_emitted_once_per_process(monkeypatch, caplog):
    monkeypatch.setenv(OLD, "5")
    with caplog.at_level(logging.WARNING, logger="yunshu_engine.settings"):
        for _ in range(100_000):
            settings.get(NEW)
    deprecations = [r for r in caplog.records if "is deprecated" in r.getMessage()]
    assert len(deprecations) == 1


def test_unknown_value_through_alias_fails_like_new_name(monkeypatch):
    monkeypatch.setenv(OLD, "abc")
    with pytest.raises(settings.SettingError, match=NEW):
        settings.get(NEW)
    monkeypatch.setenv(OLD, "0")  # below minimum 1, same rule as the new name
    with pytest.raises(settings.SettingError):
        settings.get(NEW)


def test_unset_alias_and_new_name_give_default():
    assert settings.get(NEW) == 4
    row = next(r for r in settings.effective() if r["name"] == NEW)
    assert row["source"] == "default"


def test_unknown_names_treats_alias_as_known(monkeypatch):
    names = [n for n, _ in settings.unknown_names({OLD: "1", "YUNSHU_NOPE_X": "1"})]
    assert OLD not in names
    assert "YUNSHU_NOPE_X" in names


def test_registry_aliases_are_sane():
    seen: dict[str, str] = {}
    for s in settings.REGISTRY.values():
        for old in s.aliases:
            assert old not in settings.REGISTRY, old
            assert old not in seen, f"{old} aliases both {seen[old]} and {s.name}"
            assert old.startswith("YUNSHU_")
            seen[old] = s.name
    assert seen == {k: v for k, v in settings.ALIASES.items()}


def test_duplicate_or_shadowing_alias_is_rejected():
    with pytest.raises(RuntimeError):
        settings._add("YUNSHU_TESTALIAS_DUP", "int", 1, "d", "cli", aliases=(OLD,))
    with pytest.raises(RuntimeError):
        settings._add(
            "YUNSHU_TESTALIAS_SELF",
            "int",
            1,
            "d",
            "cli",
            aliases=("YUNSHU_TESTALIAS_SELF",),
        )
    with pytest.raises(RuntimeError):
        settings._add(
            "YUNSHU_TESTALIAS_NEWNAME", "int", 1, "d", "cli", aliases=(PLAIN,)
        )
    with pytest.raises(RuntimeError):
        settings._add(OLD, "int", 1, "d", "cli")


def test_config_docs_contain_alias(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "gen_config_docs", ROOT / "scripts" / "gen_config_docs.py"
    )
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    text = gen.render()
    assert f"| `{OLD}` | `{NEW}` |" in text
    assert "## Aliases" in text


def test_plain_get_has_no_alias_overhead():
    """A setting without aliases must not get slower: 100k get() calls cost at
    most 2x the same number of direct source reads (env + file)."""

    def bench(fn, n=100_000):
        best = float("inf")
        for _ in range(3):
            t0 = time.perf_counter()
            for _ in range(n):
                fn()
            best = min(best, time.perf_counter() - t0)
        return best

    baseline = bench(lambda: (os.environ.get(PLAIN), settings._file().get(PLAIN)))
    plain = bench(lambda: settings.get(PLAIN))
    assert plain < 2 * baseline


def test_canonical_maps_alias_and_leaves_other_names():
    assert settings.canonical(OLD) == NEW
    assert settings.canonical(NEW) == NEW
    assert settings.canonical(PLAIN) == PLAIN
    assert settings.canonical("YUNSHU_NO_SUCH") == "YUNSHU_NO_SUCH"


def test_config_command_accepts_an_alias_and_acts_on_the_new_name(capsys):
    from yunshu_cli import config as cli_config

    assert cli_config._name(OLD) == NEW
    assert cli_config._name(NEW) == NEW
    with pytest.raises(typer.Exit):  # fail(): an unknown name still exits
        cli_config._name("YUNSHU_NO_SUCH_SETTING")


def test_config_set_through_an_alias_writes_the_new_name(tmp_path):
    target = tmp_path / "c.toml"
    name = settings.canonical(OLD)
    settings.write_config_value(name, "7", str(target))
    assert NEW in target.read_text() or NEW.lower() in target.read_text().lower()
    assert OLD not in target.read_text()


def test_serve_set_and_console_write_resolve_aliases_statically():
    # serve --set and the console settings write call canonical() before the registry check
    # (an old name must not be rejected as unknown once a setting is renamed)
    for rel in ("python/yunshu_cli/serve.py", "python/yunshu_gateway/routers/admin_settings.py"):
        assert "settings.canonical(" in (ROOT / rel).read_text(), rel
