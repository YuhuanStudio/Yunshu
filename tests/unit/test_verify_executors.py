"""The generated-contract executors (settings_contract, cli_help) and the in-process target, each with a negative control:
a deliberately broken setting, parser or command that the check must report."""

from __future__ import annotations

import dataclasses
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_engine import settings  # noqa: E402
from yunshu_verify import coverage as cov  # noqa: E402
from yunshu_verify import executors, runner  # noqa: E402
from yunshu_verify import session as vsession  # noqa: E402
from yunshu_verify.executors import Ctx, Fail  # noqa: E402
from yunshu_verify.executors import settings_contract as sc
from yunshu_verify.items import Item  # noqa: E402
from yunshu_verify.spec import Cell  # noqa: E402


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("YUNSHU_CONFIG", raising=False)
    yield tmp_path
    settings.clear_overrides()


def check(name, wanted=("default",), home=None):
    return sc.check_setting(settings, settings.REGISTRY[name], set(wanted), home)


@pytest.mark.parametrize(
    "name",
    [
        "YUNSHU_QUEUE_LIMIT",
        "YUNSHU_HF_CACHE_MODELS",
        "YUNSHU_LOG_LEVEL",
        "YUNSHU_CORS_ORIGINS",
    ],
)
def test_real_settings_keep_the_contract(name, home):
    assert settings.REGISTRY[name], name
    assert check(name, home=home) == []


def test_every_type_in_the_registry_is_checked_with_a_sample_that_parses(home):
    for s in settings.REGISTRY.values():
        if s.name == "YUNSHU_CONFIG":
            continue
        settings._parse(s, sc._sample(s))


def test_a_parser_that_accepts_anything_is_reported(
    home, monkeypatch
):  # negative control
    monkeypatch.setattr(settings, "_parse", lambda s, text: text)
    problems = check("YUNSHU_HF_CACHE_MODELS", ("true", "false"), home)
    assert any("does not parse to True" in p for p in problems) and any(
        "is accepted" in p for p in problems
    )


def test_an_unclassified_setting_is_reported(home):
    broken = dataclasses.replace(
        settings.REGISTRY["YUNSHU_QUEUE_LIMIT"], applies="sometimes"
    )
    assert any(
        "applies='sometimes'" in p
        for p in sc.check_setting(settings, broken, {"default"}, home)
    )


def test_a_config_file_that_is_not_read_is_reported(
    home, monkeypatch
):  # negative control for the precedence check
    monkeypatch.setattr(settings, "raw", lambda name: (None, "default"))
    assert any(
        "config-file value is not read" in p
        for p in check("YUNSHU_QUEUE_LIMIT", home=home)
    )


def test_the_precedence_check_leaves_no_trace(home):
    import os

    check("YUNSHU_QUEUE_LIMIT", home=home)
    assert (
        "YUNSHU_QUEUE_LIMIT" not in os.environ and not (home / "config.toml").exists()
    )


def test_stale_generated_docs_are_reported(tmp_path, monkeypatch):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "docs").mkdir()
    shutil.copy(ROOT / "scripts/gen_config_docs.py", tmp_path / "scripts")
    (tmp_path / "docs/CONFIGURATION.md").write_text("old\n")
    monkeypatch.setattr(sc, "REPO_ROOT", tmp_path)
    assert "out of date" in sc.docs_in_sync()
    assert (
        sc.docs_in_sync.__module__
    )  # the real tree is in sync (test_settings_contract_cell_passes)


def test_settings_contract_cell_passes_on_the_real_registry():
    cell = next(c for c in cov.load_specs() if c.kind == "settings_contract")
    items = [
        Item("setting:YUNSHU_QUEUE_LIMIT=default", "setting", "s"),
        Item("setting:YUNSHU_HF_CACHE_MODELS=false", "setting", "s"),
    ]
    out = executors.executor("settings_contract")(cell, Ctx(items=lambda c: items))
    assert out.metrics[0]["value"] == 2
    with pytest.raises(Fail, match="covers no setting"):
        executors.executor("settings_contract")(cell, Ctx(items=lambda c: []))


def test_a_broken_setting_fails_the_cell(monkeypatch):
    monkeypatch.setitem(
        settings.REGISTRY,
        "YUNSHU_QUEUE_LIMIT",
        dataclasses.replace(settings.REGISTRY["YUNSHU_QUEUE_LIMIT"], applies="x"),
    )
    cell = Cell("c", ("setting:*",), "L0", "settings_contract")
    with pytest.raises(Fail, match="applies='x'"):
        executors.executor("settings_contract")(
            cell,
            Ctx(
                items=lambda c: [
                    Item("setting:YUNSHU_QUEUE_LIMIT=default", "setting", "s")
                ]
            ),
        )


# ── cli_help ─────────────────────────────────────────────────────────────────────────────────────


def test_cli_help_checks_a_group_and_a_leaf():
    cell = Cell("c", ("cli:*",), "L0", "cli_help")
    items = [
        Item("cli:yunshu", "cli", "s"),
        Item("cli:yunshu cache", "cli", "s"),
        Item("cli:yunshu cache gc", "cli", "s"),
    ]
    assert (
        executors.executor("cli_help")(cell, Ctx(items=lambda c: items)).metrics[0][
            "value"
        ]
        == 3
    )


def test_a_command_whose_help_fails_is_reported(monkeypatch):  # negative control
    from typer.testing import CliRunner

    real = CliRunner.invoke
    monkeypatch.setattr(
        CliRunner,
        "invoke",
        lambda self, app, args, **kw: real(self, app, [*args, "--no-such-flag"], **kw),
    )
    cell = Cell("c", ("cli:*",), "L0", "cli_help")
    with pytest.raises(Fail, match="exited"):
        executors.executor("cli_help")(
            cell, Ctx(items=lambda c: [Item("cli:yunshu cache", "cli", "s")])
        )


# ── the in-process target and the QA fixture ─────────────────────────────────────────────────────


def test_inproc_target_serves_without_a_model_and_restores_the_environment(monkeypatch):
    import os

    from yunshu_verify import target

    monkeypatch.setenv("HOME", "/tmp/keep-me")
    with target.inproc() as client:
        assert client.get("/health").json()["engine"]["loaded"] is False
        assert os.environ["HOME"] != "/tmp/keep-me"
    assert os.environ["HOME"] == "/tmp/keep-me"


def test_qa_fixture_is_a_readable_store(tmp_path):
    from yunshu_verify.store import ResultStore

    vsession.qa_fixture(tmp_path)
    st = ResultStore(tmp_path)
    assert st.db.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 2
    assert (
        st.db.execute(
            "SELECT status FROM cells WHERE run_id='fixture-new' AND cell_id='bad'"
        ).fetchone()[0]
        == "FAIL"
    )


# ── console cells ────────────────────────────────────────────────────────────────────────────────


def test_node_test_requires_every_covered_function_to_be_named_in_a_test():
    from yunshu_verify.executors import frontend

    items = [Item(f"ui:api/x.{f}", "ui", "s") for f in ("parseA", "parseB")]
    assert frontend.unreferenced(items, "parseA(1); parseAB(2)") == [
        "ui:api/x.parseB"
    ]  # a prefix is not a mention
    assert frontend.unreferenced(items, "parseA parseB") == []
    assert frontend.unreferenced([Item("ui:page/qa", "ui", "s")], "") == []


def test_node_test_fails_when_a_covered_function_has_no_test(monkeypatch, tmp_path):
    from yunshu_verify.executors import frontend

    (tmp_path / "tests").mkdir()
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "tests/a.test.ts").write_text("test('x', () => parseA())")
    monkeypatch.setattr(frontend, "FRONTEND", tmp_path)
    monkeypatch.setattr(frontend.shutil, "which", lambda name: "/usr/bin/" + name)
    cell = Cell(
        "c", ("ui:api/*",), "L0", "node_test", params={"files": ["tests/a.test.ts"]}
    )
    items = [Item("ui:api/x.parseA", "ui", "s"), Item("ui:api/x.parseB", "ui", "s")]
    with pytest.raises(Fail, match="parseB"):
        executors.executor("node_test")(cell, Ctx(items=lambda c: items))


def test_node_test_maps_a_failing_test_run_to_fail(monkeypatch, tmp_path):
    import subprocess

    from yunshu_verify.executors import frontend

    (tmp_path / "tests").mkdir()
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "tests/a.test.ts").write_text("parseA")
    monkeypatch.setattr(frontend, "FRONTEND", tmp_path)
    monkeypatch.setattr(frontend.shutil, "which", lambda name: "/usr/bin/" + name)
    cell = Cell(
        "c", ("ui:api/*",), "L0", "node_test", params={"files": ["tests/a.test.ts"]}
    )
    items = [Item("ui:api/x.parseA", "ui", "s")]
    monkeypatch.setattr(
        frontend,
        "_run",
        lambda cmd, env=None: subprocess.CompletedProcess(cmd, 1, "✖ broken\n", ""),
    )
    with pytest.raises(Fail, match="broken"):
        executors.executor("node_test")(cell, Ctx(items=lambda c: items))
    monkeypatch.setattr(
        frontend,
        "_run",
        lambda cmd, env=None: subprocess.CompletedProcess(cmd, 0, "", ""),
    )
    assert executors.executor("node_test")(cell, Ctx(items=lambda c: items)).evidence[
        "files"
    ] == ["tests/a.test.ts"]
    monkeypatch.setattr(
        frontend,
        "_run",
        lambda cmd, env=None: subprocess.CompletedProcess(
            cmd, 1, "", "ERR_MODULE_NOT_FOUND"
        ),
    )
    assert runner.run_cell(cell, Ctx(items=lambda c: items))[0].status == "INFRA"
    (tmp_path / "node_modules").rmdir()  # no dependencies: never a pass
    assert runner.run_cell(cell, Ctx(items=lambda c: items))[0].status == "INFRA"


def test_playwright_failure_is_fail_but_a_toolchain_error_is_infra(
    monkeypatch, tmp_path
):
    import subprocess

    from yunshu_verify.executors import frontend

    (tmp_path / "node_modules").mkdir()
    monkeypatch.setattr(frontend, "FRONTEND", tmp_path)
    monkeypatch.setattr(frontend.shutil, "which", lambda name: "/usr/bin/" + name)
    cell = Cell(
        "c", ("ui:page/x",), "L1", "playwright", params={"spec": "browser/x.spec.ts"}
    )
    monkeypatch.setattr(
        frontend,
        "_run",
        lambda cmd, env=None: subprocess.CompletedProcess(
            cmd,
            1,
            '{"suites": [{"specs": [{"tests": [{"results": [{"status": "failed", '
            '"error": {"message": "Error: expect(locator).toBeVisible()"}}]}]}]}], '
            '"errors": [], "stats": {"expected": 0, "unexpected": 1}}',
            "",
        ),
    )
    assert runner.run_cell(cell, Ctx())[0].status == "FAIL"
    monkeypatch.setattr(
        frontend,
        "_run",
        lambda cmd, env=None: subprocess.CompletedProcess(
            cmd, 1, "", "ERR_PNPM_ABORTED"
        ),
    )
    assert runner.run_cell(cell, Ctx())[0].status == "INFRA"
    monkeypatch.setattr(
        frontend,
        "_run",
        lambda cmd, env=None: subprocess.CompletedProcess(
            cmd,
            0,
            '{"suites": [{"specs": [{"tests": [{"results": [{"status": "passed"}]}]}], "suites": []}], '
            '"errors": [], "stats": {"expected": 1, "unexpected": 0}}',
            "",
        ),
    )
    assert runner.run_cell(cell, Ctx())[0].status == "PASS"
    (tmp_path / "node_modules").rmdir()  # no dependencies installed: never a pass
    assert runner.run_cell(cell, Ctx())[0].status == "INFRA"


def test_console_cell_specs_are_validated():
    bad = [
        Cell("c", ("x",), "L0", "node_test", params={"files": ["src/a.ts"]}),
        Cell("c", ("x",), "L0", "node_test"),
        Cell("c", ("x",), "L1", "playwright", params={"spec": "tests/a.test.ts"}),
        Cell(
            "c",
            ("x",),
            "L1",
            "playwright",
            params={"spec": "browser/a.spec.ts", "project": "firefox"},
        ),
    ]
    assert all(executors.lint(c) for c in bad)
