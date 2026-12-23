"""The YUNSHU_* settings registry: parsing, precedence, config file, typo guard,
the experimental budget, generated docs, the no-raw-read rule and `yunshu config`."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from yunshu_engine import settings

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in list(settings.REGISTRY) + ["YUNSHU_MTPP"]:
        monkeypatch.delenv(name, raising=False)
    settings.clear_overrides()
    yield
    settings.clear_overrides()


# ── parsing ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("text", ["1", "true", "YES", "on"])
def test_bool_true(monkeypatch, text):
    monkeypatch.setenv("YUNSHU_JUMP_FORWARD", text)
    assert settings.get_bool("YUNSHU_JUMP_FORWARD") is True


@pytest.mark.parametrize("text", ["0", "false", "No", "off"])
def test_bool_false(monkeypatch, text):
    monkeypatch.setenv("YUNSHU_MTP", text)
    assert settings.get_bool("YUNSHU_MTP") is False


def test_bad_values_raise(monkeypatch):
    monkeypatch.setenv("YUNSHU_MTP", "maybe")
    monkeypatch.setenv("YUNSHU_DEFAULT_MAX_TOKENS", "lots")
    monkeypatch.setenv("YUNSHU_MTP_BLOCK_SIZE", "1")  # below minimum 2
    with pytest.raises(settings.SettingError) as err:
        settings.validate(warn=False)
    msg = str(err.value)
    assert "YUNSHU_MTP=" in msg and "YUNSHU_DEFAULT_MAX_TOKENS" in msg
    assert "YUNSHU_MTP_BLOCK_SIZE" in msg


def test_typed_values(monkeypatch):
    monkeypatch.setenv("YUNSHU_DEFAULT_MAX_TOKENS", "1024")
    monkeypatch.setenv("YUNSHU_APC_DISK_GB", "2.5")
    monkeypatch.setenv("YUNSHU_TRUSTED_PROXIES", "10.0.0.1, 10.0.0.2")
    monkeypatch.setenv("YUNSHU_MCP_SERVERS", '[{"id": "a"}]')
    monkeypatch.setenv("YUNSHU_LOG_LEVEL", "debug")
    monkeypatch.setenv("YUNSHU_KV_PRECISION", "BF16")
    assert settings.get("YUNSHU_DEFAULT_MAX_TOKENS") == 1024
    assert settings.get("YUNSHU_APC_DISK_GB") == 2.5
    assert settings.get("YUNSHU_TRUSTED_PROXIES") == ("10.0.0.1", "10.0.0.2")
    assert settings.get("YUNSHU_MCP_SERVERS") == [{"id": "a"}]
    assert settings.get("YUNSHU_LOG_LEVEL") == "DEBUG"
    assert settings.get("YUNSHU_KV_PRECISION") == "bf16"


@pytest.mark.parametrize(
    ("text", "gib"), [("48", 48.0), ("48GB", 48.0), ("12.5gb", 12.5), ("disabled", 0.0)]
)
def test_memory_gb(monkeypatch, text, gib):
    monkeypatch.setenv("YUNSHU_MAX_MEMORY_GB", text)
    assert settings.get("YUNSHU_MAX_MEMORY_GB") == gib


def test_enum_rejects_unknown(monkeypatch):
    monkeypatch.setenv("YUNSHU_KV_PRECISION", "three_batch")
    with pytest.raises(settings.SettingError):
        settings.get("YUNSHU_KV_PRECISION")


def test_empty_env_is_unset_except_persona(monkeypatch):
    monkeypatch.setenv("YUNSHU_DEFAULT_MAX_TOKENS", "")
    monkeypatch.setenv("YUNSHU_OMNI_PERSONA", "")
    assert settings.get("YUNSHU_DEFAULT_MAX_TOKENS") == 0
    assert settings.get("YUNSHU_OMNI_PERSONA") == ""


def test_unregistered_name_is_a_key_error():
    with pytest.raises(KeyError):
        settings.get("YUNSHU_NOT_A_SETTING")


# ── precedence and config file ─────────────────────────────────────────


def test_precedence_cli_env_file_default(tmp_path, monkeypatch):
    cfg = tmp_path / "yunshu.toml"
    cfg.write_text(
        "default_max_tokens = 100\n[voice]\nYUNSHU_REALTIME_SILENCE_MS = 400\n"
    )
    monkeypatch.setenv("YUNSHU_CONFIG", str(cfg))
    assert settings.raw("YUNSHU_DEFAULT_MAX_TOKENS") == ("100", "file")
    assert settings.get("YUNSHU_REALTIME_SILENCE_MS") == 400
    assert settings.raw("YUNSHU_BATCH_MAX_ITEMS") == (None, "default")

    monkeypatch.setenv("YUNSHU_DEFAULT_MAX_TOKENS", "200")
    assert settings.get("YUNSHU_DEFAULT_MAX_TOKENS") == 200

    settings.set_override("YUNSHU_DEFAULT_MAX_TOKENS", 300)
    assert settings.raw("YUNSHU_DEFAULT_MAX_TOKENS") == ("300", "cli")


def test_config_file_bools_and_lists(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text('mtp = false\ntrusted_proxies = "1.2.3.4"\n')
    assert settings.load_config_file(cfg) == {
        "YUNSHU_MTP": "0",
        "YUNSHU_TRUSTED_PROXIES": "1.2.3.4",
    }


def test_override_rejects_unknown():
    with pytest.raises(KeyError):
        settings.set_override("YUNSHU_NOPE", 1)


# ── typo guard ─────────────────────────────────────────────────────────


def test_unknown_names_suggest_close_match(tmp_path, monkeypatch):
    monkeypatch.setenv("YUNSHU_MTPP", "1")
    warnings = settings.validate(warn=False)
    assert any("YUNSHU_MTPP" in w and "YUNSHU_MTP" in w for w in warnings)


def test_unknown_names_in_config_file(tmp_path, monkeypatch):
    cfg = tmp_path / "c.toml"
    cfg.write_text("defualt_max_tokens = 5\n")
    monkeypatch.setenv("YUNSHU_CONFIG", str(cfg))
    names = dict(settings.unknown_names({}))
    assert "YUNSHU_DEFUALT_MAX_TOKENS" in names
    assert "YUNSHU_DEFAULT_MAX_TOKENS" in names["YUNSHU_DEFUALT_MAX_TOKENS"]


def test_old_vlm_key_in_a_config_file_is_reported_with_the_new_name(
    tmp_path, monkeypatch
):
    """After the YUNSHU_VLM_* rename a config file that keeps an old key is still ignored (no alias), but it is reported."""
    old = "YUNSHU_" + "VLM_APC_DISK_DIR"
    cfg = tmp_path / "c.toml"
    cfg.write_text(f'{old} = "/tmp/apc"\n')
    monkeypatch.setenv("YUNSHU_CONFIG", str(cfg))
    names = dict(settings.unknown_names({}))
    assert "YUNSHU_APC_DISK_DIR" in names[old]
    warnings = settings.validate({}, warn=False)
    assert any(
        w.startswith(f"{old} is not a Yunshu setting and is ignored")
        and "did you mean" in w
        and "YUNSHU_APC_DISK_DIR" in w
        for w in warnings
    ), warnings
    assert settings.get("YUNSHU_APC_DISK_DIR") != "/tmp/apc"  # still ignored


# ── registry discipline ────────────────────────────────────────────────


def test_experimental_budget():
    exp = [s for s in settings.REGISTRY.values() if s.stability == "experimental"]
    assert len(exp) <= settings.MAX_EXPERIMENTAL, [s.name for s in exp]
    for s in exp:
        assert s.decide, f"{s.name} needs decide= (the measurement that settles it)"
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", s.added), (
            f"{s.name} needs added=YYYY-MM-DD"
        )


def test_internal_is_tiny():
    internal = [s for s in settings.REGISTRY.values() if s.stability == "internal"]
    assert len(internal) <= 3, [s.name for s in internal]


def test_every_setting_is_well_formed():
    for s in settings.REGISTRY.values():
        assert s.name.startswith("YUNSHU_")
        assert s.stability in ("stable", "experimental", "internal")
        assert s.description.endswith("."), s.name
        if s.stability != "experimental":
            assert not s.decide and not s.added, s.name
        if s.type == "enum":
            assert s.default in s.choices, s.name


# Settings whose default still has no recorded source (model card, spec, measurement, reason).
# Frozen debt: it may only shrink. Give a setting a default_source and delete it here.
NO_DEFAULT_SOURCE = frozenset(
    (
        "YUNSHU_ANE_FFN_MIN_ROWS",
        "YUNSHU_APC_WARM_SHARE",
        "YUNSHU_CACHE_STALE_DAYS",
        "YUNSHU_CHAT_COMPLETIONS_MAX",
        "YUNSHU_CODE_EXECUTION_MEMORY_MB",
        "YUNSHU_CODE_EXECUTION_TIMEOUT",
        "YUNSHU_CODE_EXECUTION_TTL_MIN",
        "YUNSHU_COMPACT_MAX_TOKENS",
        "YUNSHU_CONSOLE_DISCOVER_S",
        "YUNSHU_CONVERSATION_MAX_ITEMS",
        "YUNSHU_DRAIN_TIMEOUT",
        "YUNSHU_MAX_LORAS",
        "YUNSHU_MCP_CONNECTOR_MAX_BYTES",
        "YUNSHU_MCP_CONNECTOR_TIMEOUT",
        "YUNSHU_OMNI_THINKER_MAX",
        "YUNSHU_PREFILL_ATTENTION",
        "YUNSHU_PREFILL_MATMUL",
        "YUNSHU_PROGRESS_INTERVAL_S",
        "YUNSHU_REALTIME_BARGE_IN_MS",
        "YUNSHU_REALTIME_MAX_CONVERSATION_ITEMS",
        "YUNSHU_REALTIME_MAX_INPUT_AUDIO_BYTES",
        "YUNSHU_SERVER_TOOL_DEADLINE",
        "YUNSHU_SERVER_TOOL_MAX_ITERATIONS",
        "YUNSHU_SLOW_REQUEST_THRESHOLD",
        "YUNSHU_STARTUP_TIMEOUT",
        "YUNSHU_WEB_FETCH_MAX_BYTES",
        "YUNSHU_WEB_FETCH_MAX_TEXT_CHARS",
        "YUNSHU_WEB_FETCH_TIMEOUT",
        "YUNSHU_WEB_SEARCH_CACHE_TTL",
        "YUNSHU_WEB_SEARCH_RESULTS",
        "YUNSHU_WS_MAX_INFLIGHT",
        "YUNSHU_WS_PING_INTERVAL",
    )
)


def test_every_default_has_a_source():
    for s in settings.REGISTRY.values():
        if s.default_source:
            kind, _, why = s.default_source.partition(": ")
            assert kind in settings.DEFAULT_SOURCE_KINDS and why.strip(), (
                f"{s.name}: default_source must read '<kind>: <evidence>', kind in "
                f"{settings.DEFAULT_SOURCE_KINDS}"
            )
            assert "\n" not in s.default_source and "|" not in s.default_source, s.name
            assert s.name not in NO_DEFAULT_SOURCE, (
                f"{s.name} has a source: drop it from NO_DEFAULT_SOURCE"
            )
        else:
            assert s.name in NO_DEFAULT_SOURCE, (
                f"{s.name}: new setting needs default_source="
            )


def test_docs_in_sync():
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "gen_config_docs.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout + r.stderr


# ── nothing reads YUNSHU_* from the environment directly ───────────────

_RAW_READ = re.compile(
    r"""(?:environ\s*\.\s*(?:get|setdefault|pop)|getenv)\s*\(\s*[fr]?["']YUNSHU_"""
    r"""|environ\s*\[\s*[fr]?["']YUNSHU_\w*["']\s*\](?!\s*=[^=])"""
    r"""|["']YUNSHU_\w*["']\s+in\s+(?:\w+\.)*environ\b"""
)


def test_no_raw_yunshu_env_reads():
    offenders = []
    for path in (ROOT / "python").rglob("*.py"):
        if path == ROOT / "python" / "yunshu_engine" / "settings.py":
            continue
        text = path.read_text()
        for m in _RAW_READ.finditer(text):
            line = text.count("\n", 0, m.start()) + 1
            offenders.append(f"{path.relative_to(ROOT)}:{line}")
    assert not offenders, "read these through yunshu_engine.settings: " + ", ".join(
        offenders
    )


def test_every_mentioned_name_is_registered():
    """Code and docstrings only name real settings (catches stale flags)."""
    # LAYER2 is a structured log record prefix, not an environment setting.
    # YUNSHU_SRC: the telemetry probe's own TFB_YUNSHU_SRC variable (python/yunshu_verify/probes.py).
    allowed = {"YUNSHU_NAME", "YUNSHU_LOGGERS", "YUNSHU_LAYER2", "YUNSHU_SRC"}
    stale = set()
    for path in (ROOT / "python").rglob("*.py"):
        for name in re.findall(r"YUNSHU_[A-Z0-9_]*[A-Z0-9]", path.read_text()):
            if name not in settings.REGISTRY and name not in allowed:
                stale.add(f"{path.relative_to(ROOT)}: {name}")
    assert not stale, sorted(stale)


# ── CLI ────────────────────────────────────────────────────────────────


def test_cli_config_json(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from yunshu_cli import app

    cfg = tmp_path / "c.toml"
    cfg.write_text("default_max_tokens = 77\n")
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "s3cret")
    r = CliRunner().invoke(app, ["config", "--json", "--config", str(cfg)])
    assert r.exit_code == 0, r.output
    rows = {row["name"]: row for row in json.loads(r.output)["settings"]}
    assert rows["YUNSHU_DEFAULT_MAX_TOKENS"]["value"] == 77
    assert rows["YUNSHU_DEFAULT_MAX_TOKENS"]["source"] == "file"
    assert rows["YUNSHU_AUTH_TOKEN"]["value"] == "***"
    # KV precision is the user's memory/quality choice: a stable setting
    assert rows["YUNSHU_KV_PRECISION"]["value"] == "bf16"


def test_cli_config_all_table():
    from typer.testing import CliRunner

    from yunshu_cli import app

    r = CliRunner().invoke(app, ["config", "--all", "--json"])
    assert r.exit_code == 0, r.output
    assert "YUNSHU_DEFAULT_MAX_TOKENS" in {
        row["name"] for row in json.loads(r.output)["settings"]
    }


def test_cli_serve_set_rejects_unknown_key():
    from typer.testing import CliRunner

    from yunshu_cli import app

    r = CliRunner().invoke(app, ["serve", "--set", "mtpp=1"])
    assert r.exit_code == 2
    assert "YUNSHU_MTP" in r.output


def test_path_settings_expand_the_home_directory(monkeypatch, tmp_path):
    # A "~/..." default used to reach Path() unexpanded and create ./~/.cache/... in the cwd.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("YUNSHU_APC_DISK_DIR", "~/elsewhere")
    assert settings.get("YUNSHU_APC_DISK_DIR") == str(tmp_path / "elsewhere")
    for name, s in settings.REGISTRY.items():
        if s.type == "path":
            assert not str(settings.get(name) or "").startswith("~"), name


def test_mtp_block_size_doc_matches_flashnext_default():
    # Flash-Next (qwen4) MTP uses block 2 when unset (qwen4_mtp.configure_lane); the doc must say so.
    from yunshu_engine.settings import REGISTRY

    assert (
        "2 for Flash-Next (qwen4) MTP" in REGISTRY["YUNSHU_MTP_BLOCK_SIZE"].description
    )


# ── hot-path file cache ───────────────────────────────────────────────


def test_config_file_is_not_restatted_on_every_get(tmp_path, monkeypatch):
    cfg = tmp_path / "c.toml"
    cfg.write_text("default_max_tokens = 100\n")
    monkeypatch.setenv("YUNSHU_CONFIG", str(cfg))
    calls = []
    real = settings._config_path
    monkeypatch.setattr(settings, "_config_path", lambda: calls.append(1) or real())
    monkeypatch.setattr(settings, "_now", lambda: 1000.0, raising=False)
    monkeypatch.setattr(settings, "_file_checked", None, raising=False)
    for _ in range(200):
        assert settings.get("YUNSHU_DEFAULT_MAX_TOKENS") == 100
    assert len(calls) == 1


def test_config_write_is_seen_at_once(tmp_path, monkeypatch):
    cfg = tmp_path / "c.toml"
    monkeypatch.setenv("YUNSHU_CONFIG", str(cfg))
    monkeypatch.setattr(settings, "_now", lambda: 1000.0, raising=False)
    settings.write_config_value("YUNSHU_DEFAULT_MAX_TOKENS", 111, cfg)
    assert settings.get("YUNSHU_DEFAULT_MAX_TOKENS") == 111
    settings.write_config_value("YUNSHU_DEFAULT_MAX_TOKENS", 222, cfg)
    assert settings.get("YUNSHU_DEFAULT_MAX_TOKENS") == 222


def test_external_config_edit_is_seen_after_the_recheck_window(tmp_path, monkeypatch):
    cfg = tmp_path / "c.toml"
    cfg.write_text("default_max_tokens = 100\n")
    monkeypatch.setenv("YUNSHU_CONFIG", str(cfg))
    clock = [1000.0]
    monkeypatch.setattr(settings, "_now", lambda: clock[0], raising=False)
    monkeypatch.setattr(settings, "_file_checked", None, raising=False)
    assert settings.get("YUNSHU_DEFAULT_MAX_TOKENS") == 100
    cfg.write_text("default_max_tokens = 300\n")  # another process writes the file
    clock[0] += getattr(settings, "_FILE_RECHECK_S", 0.5) / 2
    assert settings.get("YUNSHU_DEFAULT_MAX_TOKENS") == 100  # still inside the window
    clock[0] += getattr(settings, "_FILE_RECHECK_S", 0.5)
    assert settings.get("YUNSHU_DEFAULT_MAX_TOKENS") == 300


def test_config_source_change_rechecks_at_once(tmp_path, monkeypatch):
    a = tmp_path / "a.toml"
    b = tmp_path / "b.toml"
    a.write_text("default_max_tokens = 1\n")
    b.write_text("default_max_tokens = 2\n")
    monkeypatch.setattr(settings, "_now", lambda: 1000.0, raising=False)
    monkeypatch.setenv("YUNSHU_CONFIG", str(a))
    assert settings.get("YUNSHU_DEFAULT_MAX_TOKENS") == 1
    monkeypatch.setenv("YUNSHU_CONFIG", str(b))
    assert settings.get("YUNSHU_DEFAULT_MAX_TOKENS") == 2


# ── renamed settings (no alias, no compatibility layer) ─────────────────

# Old -> new names of the q5c rename. The old spelling is built from parts so this file
# is the one place it is written out; the static scan below skips this file.
_OLD_PREFIX = "YUNSHU_" + "VLM_"
RENAMED = {
    _OLD_PREFIX + "APC_DISK": "YUNSHU_APC_DISK",
    _OLD_PREFIX + "APC_DISK_DIR": "YUNSHU_APC_DISK_DIR",
    _OLD_PREFIX + "APC_DISK_ENCODING": "YUNSHU_APC_DISK_ENCODING",
    _OLD_PREFIX + "APC_DISK_GB": "YUNSHU_APC_DISK_GB",
    _OLD_PREFIX + "APC_DISK_TIERS": "YUNSHU_APC_DISK_TIERS",
    _OLD_PREFIX + "APC_DRAFT_WINDOW_GB": "YUNSHU_APC_DRAFT_WINDOW_GB",
    _OLD_PREFIX + "APC_MEMORY_GB": "YUNSHU_APC_MEMORY_GB",
    _OLD_PREFIX + "APC_PERSIST": "YUNSHU_APC_PERSIST",
    _OLD_PREFIX + "APC_RESERVE_GB": "YUNSHU_APC_RESERVE_GB",
    _OLD_PREFIX + "APC_WARM": "YUNSHU_APC_WARM",
    _OLD_PREFIX + "APC_WARM_SHARE": "YUNSHU_APC_WARM_SHARE",
    _OLD_PREFIX + "DRAFT": "YUNSHU_DRAFT",
    _OLD_PREFIX + "MAX_IMAGE_BYTES": "YUNSHU_MEDIA_MAX_IMAGE_BYTES",
    _OLD_PREFIX + "MAX_VIDEO_BYTES": "YUNSHU_MEDIA_MAX_VIDEO_BYTES",
    _OLD_PREFIX + "INSECURE_SSL": "YUNSHU_MEDIA_INSECURE_SSL",
}


def test_renamed_settings_registered_under_new_names_only():
    assert len(RENAMED) == 15
    assert not set(RENAMED) & set(settings.REGISTRY)
    assert set(RENAMED.values()) <= set(settings.REGISTRY)


def test_old_renamed_name_is_an_unknown_setting(monkeypatch):
    old = _OLD_PREFIX + "DRAFT"
    names = dict(settings.unknown_names({old: "mtp"}))
    assert old in names
    assert "YUNSHU_DRAFT" in names[old]


def test_no_old_vlm_setting_spelling_in_code_or_tests():
    import subprocess

    # tracked files only: a gitignored local build (python/yunshu_gateway/console_static) is not source
    tracked = subprocess.run(
        ["git", "ls-files", "python", "tests", "scripts"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    scanned = 0
    hits = []
    for rel in tracked:
        path = ROOT / rel
        if not path.is_file() or path.resolve() == Path(__file__).resolve():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        scanned += 1
        if _OLD_PREFIX in text:
            hits.append(rel)
    assert scanned > 100
    assert hits == []


def test_another_user_config_path_is_read_at_once(tmp_path, monkeypatch):
    """Two files inside the 0.5 s recheck window: the second read must not answer from the first file, and a
    broken second file must be an error, not the first file's values."""
    monkeypatch.delenv("YUNSHU_CONFIG", raising=False)
    monkeypatch.delenv("YUNSHU_QUEUE_LIMIT", raising=False)
    monkeypatch.setattr(settings, "_now", lambda: 100.0)
    first, second, broken = (tmp_path / n for n in ("a.toml", "b.toml", "c.toml"))
    first.write_text("queue_limit = 45\n")
    second.write_text("queue_limit = 46\n")
    broken.write_text("queue_limit = \n")
    monkeypatch.setattr(settings, "user_config_path", lambda: first)
    assert settings.get("YUNSHU_QUEUE_LIMIT") == 45
    monkeypatch.setattr(settings, "user_config_path", lambda: second)
    assert settings.get("YUNSHU_QUEUE_LIMIT") == 46
    monkeypatch.setattr(settings, "user_config_path", lambda: broken)
    with pytest.raises(settings.ConfigFileError):
        settings.get("YUNSHU_QUEUE_LIMIT")
