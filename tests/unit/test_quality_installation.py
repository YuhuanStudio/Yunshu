"""The installation's own file is reported without loading it into the measurement."""

import json
import plistlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from kldcap import qswitches  # noqa: E402

from yunshu_engine import settings  # noqa: E402
from yunshu_verify import quality_installation as installation  # noqa: E402


def _installed(tmp_path, args=(), env=None):
    plist = tmp_path / "service.plist"
    plist.write_bytes(
        plistlib.dumps(
            dict(
                ProgramArguments=["yunshu", "serve", *args],
                WorkingDirectory=str(tmp_path),
                EnvironmentVariables={"HOME": str(tmp_path), **(env or {})},
            )
        )
    )
    return plist


def test_follows_service_state_directory_and_explicit_config(tmp_path, monkeypatch):
    shell = tmp_path / "shell.toml"
    shell.write_text("max_prefill_tokens = 999\n")
    monkeypatch.setenv("YUNSHU_CONFIG", str(shell))
    measured_limit = settings.get("YUNSHU_MAX_PREFILL_TOKENS")
    state = tmp_path / "installed"
    state.mkdir()
    (state / "config.toml").write_text("max_prefill_tokens = 123\n")
    plist = _installed(tmp_path, env={"YUNSHU_HOME": "installed"})
    assert installation.stored(plist)[1] == {
        "YUNSHU_MAX_PREFILL_TOKENS": "123",
        "YUNSHU_HOME": "installed",
    }
    explicit = tmp_path / "explicit.toml"
    explicit.write_text("max_prefill_tokens = 456\n")
    for args in (
        ("--config", "~/explicit.toml"),
        ("-c", "explicit.toml"),
        ("--config=explicit.toml",),
    ):
        plist = _installed(tmp_path, args, {"YUNSHU_HOME": "installed"})
        assert installation.stored(plist) == (
            str(explicit),
            {"YUNSHU_MAX_PREFILL_TOKENS": "456", "YUNSHU_HOME": "installed"},
        )
        assert settings.get("YUNSHU_MAX_PREFILL_TOKENS") == measured_limit


def test_omissions_report_each_arm_and_part_but_never_secret_values(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('max_prefill_tokens = 123\nauth_token = "installed-credential"\n')
    plist = _installed(tmp_path, ("--config", str(config)))
    root = tmp_path / "capture"
    server = root / "J"
    server.mkdir(parents=True)
    (server / "_done.J.0of1.json").write_text("{}")
    # A measured default / independent declaration may reproduce a stored value.
    (server / "_settings.json").write_text(
        json.dumps(
            qswitches.snapshot(
                {
                    "YUNSHU_MAX_PREFILL_TOKENS": "123",
                    "YUNSHU_AUTH_TOKEN": "different-credential",
                },
                "salt",
            )
        )
    )
    (server / "_settings.1.json").write_text(
        json.dumps(
            qswitches.snapshot(
                {
                    "YUNSHU_MAX_PREFILL_TOKENS": "0",
                    "YUNSHU_AUTH_TOKEN": "installed-credential",
                },
                "salt",
            )
        )
    )
    got = installation.evidence(
        {"base": [root], "cand": [root]}, plist, switch_key="salt"
    )
    assert len(got["omitted"]) == 4
    assert len(installation.lines(got)) == 3
    for row in got["omitted"]:
        if row["name"] == "YUNSHU_AUTH_TOKEN":
            assert "stored_value" not in row and "measured_value" not in row
        else:
            assert row["stored_value"] == "123" and row["measured_value"] == "0"
    said = json.dumps(got) + "\n".join(installation.lines(got))
    assert "installed-credential" not in said and "different-credential" not in said
    assert "YUNSHU_AUTH_TOKEN" in said and "YUNSHU_MAX_PREFILL_TOKENS=123" in said
    assert config.read_text().endswith('auth_token = "installed-credential"\n')


def test_legacy_capture_and_unreadable_installation_are_explicit(tmp_path):
    assert installation.evidence({}, tmp_path / "missing")["omitted"] == []
    bad = tmp_path / "bad.plist"
    bad.write_text("broken")
    got = installation.evidence({}, bad)
    assert got["status"] == "unavailable" and installation.lines(got)
    config = tmp_path / "config.toml"
    config.write_text("max_prefill_tokens = 123\n")
    plist = _installed(tmp_path, ("--config", str(config)))
    root = tmp_path / "legacy"
    (root / "A").mkdir(parents=True)
    (root / "A" / "_done.A.0of1.json").write_text("{}")
    for name in ("B", "C"):
        (root / name).mkdir()
        (root / name / f"_done.{name}.0of1.json").write_text("{}")
    got = installation.evidence({"base": [root], "cand": [root]}, plist)
    assert got["omitted"] == []
    assert got["not_recorded"] == ["base", "cand"]
    assert installation.lines(got)[1:] == [
        "  base: installed settings not recorded",
        "  cand: installed settings not recorded",
    ]


def test_effective_snapshot_includes_cli_and_defaults_without_secret_values(
    monkeypatch,
):
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "hidden-credential")
    try:
        settings.set_override("YUNSHU_MAX_PREFILL_TOKENS", "123")
        got = qswitches.settings_snapshot("salt")
        assert got["YUNSHU_MAX_PREFILL_TOKENS"] == "123"
        assert got["YUNSHU_WEB_KEYLESS"] == "1"
        assert qswitches.matches(
            "YUNSHU_AUTH_TOKEN", "hidden-credential", got["YUNSHU_AUTH_TOKEN"], "salt"
        )
        assert "hidden-credential" not in json.dumps(got)
    finally:
        settings.clear_overrides()


def test_reports_exclude_paths_urls_free_text_and_unregistered_values(tmp_path):
    private = "private-user"
    (tmp_path / "config.toml").write_text(
        'model_dirs = "/Users/private-user/models"\n'
        'searxng_url = "https://user:private-password@host"\n'
        'allowed_hosts = "private-machine"\n'
        'some_passwd = "private-passwd"\n'
        "max_prefill_tokens = 123\n"
    )
    plist = _installed(tmp_path, ("--config", "config.toml"))
    server = tmp_path / private / "A"
    server.mkdir(parents=True)
    (server / "_done.A.0of1.json").write_text("{}")
    (server / "_settings.json").write_text("{}")
    got = installation.evidence({"base": [server.parent]}, plist)
    said = json.dumps(got) + "\n".join(installation.lines(got))
    for value in (
        private,
        "private-password",
        "private-machine",
        "private-passwd",
        str(tmp_path),
    ):
        assert value not in said
    assert "YUNSHU_SOME_PASSWD differs" in said
    assert "YUNSHU_MAX_PREFILL_TOKENS=123" in said


def test_invalid_scalar_cannot_smuggle_text_into_report():
    assert not installation.reportable("YUNSHU_MAX_PREFILL_TOKENS", "private-text")
    assert not installation.reportable("YUNSHU_MTP", "private-text")


@pytest.mark.parametrize(
    "payload",
    [
        b"<plist><dict><key>broken</key>",
        plistlib.dumps(["wrong shape"]),
        plistlib.dumps({"EnvironmentVariables": []}),
        plistlib.dumps({"ProgramArguments": [123]}),
    ],
)
def test_malformed_plist_only_costs_the_note(tmp_path, payload):
    plist = tmp_path / "service.plist"
    plist.write_bytes(payload)
    got = installation.evidence({}, plist)
    assert got["status"] == "unavailable"
    assert "unavailable" in installation.lines(got)[0]


@pytest.mark.parametrize("file", ["config", "capture"])
def test_broken_settings_only_cost_the_note(tmp_path, file):
    config = tmp_path / "config.toml"
    config.write_text("broken = [" if file == "config" else "max_prefill_tokens = 123")
    plist = _installed(tmp_path, ("--config", "config.toml"))
    server = tmp_path / "captures" / "A"
    server.mkdir(parents=True)
    (server / "_done.A.0of1.json").write_text("{}")
    (server / "_settings.json").write_text("[")
    got = installation.evidence({"base": [server.parent]}, plist)
    assert got["status"] == "unavailable"


def test_plist_environment_overrides_file_and_is_included(tmp_path):
    (tmp_path / "config.toml").write_text("max_prefill_tokens = 123")
    plist = _installed(
        tmp_path,
        ("--config", "config.toml"),
        {"YUNSHU_MAX_PREFILL_TOKENS": "456", "MLX_TEST_SWITCH": "1"},
    )
    assert installation.stored(plist)[1] == {
        "YUNSHU_MAX_PREFILL_TOKENS": "456",
        "MLX_TEST_SWITCH": "1",
    }


def test_shard_markers_do_not_duplicate_installed_evidence(tmp_path):
    (tmp_path / "config.toml").write_text("max_prefill_tokens = 123")
    plist = _installed(tmp_path, ("--config", "config.toml"))
    server = tmp_path / "capture" / "A"
    server.mkdir(parents=True)
    for shard in range(2):
        (server / f"_done.A.{shard}of2.json").write_text("{}")
    (server / "_settings.json").write_text("{}")
    got = installation.evidence({"base": [server.parent]}, plist)
    assert len(got["omitted"]) == 1
