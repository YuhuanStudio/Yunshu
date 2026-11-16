"""The ``node_test`` and ``playwright`` executors: a failed assertion is FAIL, an environment or toolchain problem is INFRA,
and the child process never inherits a YUNSHU_* setting or the in-process fixture's HOME.

No node, pnpm or browser runs here: ``_run`` is replaced by a fake that returns a canned process result (or cannot
start), and the frontend directory is a temporary one. Each classification has a negative control that must land on
the other status.
"""

from __future__ import annotations

import json
import pwd
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import runner, target  # noqa: E402
from yunshu_verify.executors import Ctx, frontend  # noqa: E402
from yunshu_verify.spec import parse_cell  # noqa: E402

REAL_HOME = pwd.getpwuid(__import__("os").getuid()).pw_dir


def node_cell():
    return parse_cell(
        "node_cell",
        {
            "covers": ["ui:page/x"],
            "level": "L0",
            "kind": "node_test",
            "files": ["tests/x.test.ts"],
        },
        "t.toml",
    )


def pw_cell(project="chromium"):
    return parse_cell(
        "pw_cell",
        {
            "covers": ["ui:page/x"],
            "level": "L1",
            "kind": "playwright",
            "spec": "browser/x.spec.ts",
            "project": project,
        },
        "t.toml",
    )


@pytest.fixture
def fe(tmp_path, monkeypatch):
    """A frontend/ with node_modules and one test file; node and pnpm resolve to fake paths."""
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "x.test.ts").write_text("// test\n", encoding="utf-8")
    monkeypatch.setattr(frontend, "FRONTEND", tmp_path)
    monkeypatch.setattr(frontend.shutil, "which", lambda name: f"/fake/bin/{name}")
    monkeypatch.setattr(target, "free_port", lambda: 18995)
    return tmp_path


class Proc:
    def __init__(self, rc=0, stdout="", stderr=""):
        self.returncode, self.stdout, self.stderr = rc, stdout, stderr


def fake_run(monkeypatch, result, seen=None):
    """Make ``_run`` answer with ``result`` (a Proc, or an exception to raise), recording the call's environment."""

    def _run(cmd, env=None):
        if seen is not None:
            seen.append({"cmd": cmd, "env": dict(env or {})})
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(frontend, "_run", _run)


def report(message="", status="failed", expected=0, unexpected=1, top_errors=()):
    """A Playwright JSON report with one result; ``message`` is that result's error."""
    results = (
        [{"status": status, "error": {"message": message}}]
        if message
        else [{"status": "passed"}]
    )
    return json.dumps(
        {
            "suites": [{"specs": [{"tests": [{"results": results}]}], "suites": []}],
            "errors": [{"message": m} for m in top_errors],
            "stats": {"expected": expected, "unexpected": unexpected},
        }
    )


# ── node_test ────────────────────────────────────────────────────────────────────────────────────


def test_node_assertion_failure_is_fail(fe, monkeypatch):
    fake_run(
        monkeypatch,
        Proc(1, stdout="# Subtest: x\nnot ok 1 - adds\n  error: 'expected 2'\n"),
    )
    out, _ = runner.run_cell(node_cell(), Ctx())
    assert out.status == "FAIL"
    assert "not ok 1" in out.reasons[0]


def test_node_missing_package_is_infra_not_fail(fe, monkeypatch):
    # The module graph never loaded: a dependency is absent, so no test ran. This must not read as a product FAIL.
    stderr = (
        "Error [ERR_MODULE_NOT_FOUND]: Cannot find package 'katex' imported from x.ts\n"
    )
    fake_run(
        monkeypatch, Proc(1, stdout="# Subtest: x\nnot ok 1 - adds\n", stderr=stderr)
    )
    out, _ = runner.run_cell(node_cell(), Ctx())
    assert out.status == "INFRA", out.reasons


def test_node_cannot_start_is_infra(fe, monkeypatch):
    fake_run(monkeypatch, FileNotFoundError(2, "No such file", "node"))
    out, _ = runner.run_cell(node_cell(), Ctx())
    assert out.status == "INFRA"


def test_node_pass_is_pass(fe, monkeypatch):
    fake_run(monkeypatch, Proc(0, stdout="# pass 1\n# fail 0\n"))
    out, _ = runner.run_cell(node_cell(), Ctx())
    assert out.status == "PASS"


# ── playwright: classification of the JSON report ────────────────────────────────────────────────


@pytest.mark.parametrize(
    "stdout, rc",
    [
        (report("Error: expect(locator).toBeVisible()\n\nExpected: visible"), 1),
        (report("AssertionError: expected 3 to equal 4"), 1),
    ],
)
def test_playwright_failed_assertion_is_fail(fe, monkeypatch, stdout, rc):
    fake_run(monkeypatch, Proc(rc, stdout=stdout))
    out, _ = runner.run_cell(pw_cell(), Ctx())
    assert out.status == "FAIL", out.reasons


@pytest.mark.parametrize(
    "stdout, rc",
    [
        # the browser could not launch: the failing test's error is the launcher's, not an assertion
        (report("browserType.launch: Executable doesn't exist at /x/chromium"), 1),
        # the vite console server never came up: a global error of the runner
        (
            report(
                top_errors=[
                    "Error: Process from config.webServer was not able to start. Exit code: 1"
                ],
                expected=0,
                unexpected=0,
            ),
            1,
        ),
        # a page could not reach the server: a refused connection, with the assertion wrapper around it
        (
            report(
                "Error: expect(page).toHaveTitle(): net::ERR_CONNECTION_REFUSED at http://127.0.0.1:18995/"
            ),
            1,
        ),
        # a timeout that names no assertion: the cause is unknown, so it is not a verdict on the page
        (report("Test timeout of 30000ms exceeded."), 1),
        # pnpm prompted or refused to run: no report at all
        ("", 1),
    ],
)
def test_playwright_toolchain_or_server_problem_is_infra(fe, monkeypatch, stdout, rc):
    fake_run(monkeypatch, Proc(rc, stdout=stdout, stderr="ERR_PNPM_NO_SUCH_FILE"))
    out, _ = runner.run_cell(pw_cell(), Ctx())
    assert out.status == "INFRA", out.reasons


def test_playwright_pass_is_pass(fe, monkeypatch):
    fake_run(monkeypatch, Proc(0, stdout=report(expected=3, unexpected=0)))
    out, _ = runner.run_cell(pw_cell(), Ctx())
    assert out.status == "PASS"


def test_playwright_zero_tests_is_infra_not_pass(fe, monkeypatch):
    fake_run(monkeypatch, Proc(0, stdout=report(expected=0, unexpected=0)))
    out, _ = runner.run_cell(pw_cell(), Ctx())
    assert out.status == "INFRA"


def test_playwright_cannot_start_is_infra(fe, monkeypatch):
    fake_run(monkeypatch, FileNotFoundError(2, "No such file", "pnpm"))
    out, _ = runner.run_cell(pw_cell(), Ctx())
    assert out.status == "INFRA"


def test_playwright_failure_is_fail_even_with_a_pass_in_the_same_run(fe, monkeypatch):
    # one test passed and one failed an expect: the run is a FAIL, the passing test does not hide it
    body = json.loads(
        report("Error: expect(locator).toHaveText()", expected=1, unexpected=1)
    )
    body["suites"][0]["specs"].append({"tests": [{"results": [{"status": "passed"}]}]})
    fake_run(monkeypatch, Proc(1, stdout=json.dumps(body)))
    out, _ = runner.run_cell(pw_cell(), Ctx())
    assert out.status == "FAIL"


# ── environment: the child never inherits YUNSHU_* or the fixture's HOME ─────────────────────────


def test_node_child_env_has_no_yunshu_setting(fe, monkeypatch):
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    monkeypatch.setenv("YUNSHU_CONSOLE_HOST", "0.0.0.0")
    seen: list = []
    fake_run(monkeypatch, Proc(0), seen)
    runner.run_cell(node_cell(), Ctx())
    env = seen[0]["env"]
    assert not [k for k in env if k.startswith("YUNSHU_")], sorted(env)


def test_playwright_child_env_is_clean_and_uses_the_real_home(
    fe, monkeypatch, tmp_path
):
    # the in-process fixture points HOME at a throwaway directory and turns auth off while a cell runs
    monkeypatch.setenv("HOME", str(tmp_path / "fixture-home"))
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    monkeypatch.setenv("YUNSHU_CONFIG", "/tmp/x.toml")
    seen: list = []
    fake_run(monkeypatch, Proc(0, stdout=report(expected=1, unexpected=0)), seen)
    runner.run_cell(pw_cell(), Ctx())
    env = seen[0]["env"]
    assert not [k for k in env if k.startswith("YUNSHU_")], sorted(env)
    assert env["CI"] == "true"
    assert (
        env["HOME"] == REAL_HOME
    )  # the browser cache and pnpm store live under the real home
    assert env["PLAYWRIGHT_PORT"] == "18995"
    assert env["npm_config_verify_deps_before_run"] == "false"
    assert "PATH" in env


def test_child_env_drops_any_key_outside_the_allowlist(monkeypatch):
    monkeypatch.setenv("SOME_SECRET_TOKEN", "abc")
    monkeypatch.setenv("PATH", "/usr/bin")
    env = frontend.child_env()
    assert "SOME_SECRET_TOKEN" not in env
    assert env["PATH"] == "/usr/bin"
    assert env["CI"] == "true"


def test_run_passes_devnull_stdin_so_a_prompt_cannot_wait(monkeypatch, tmp_path):
    calls = {}

    def fake_subprocess_run(cmd, **kw):
        calls.update(kw)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(frontend.subprocess, "run", fake_subprocess_run)
    frontend._run(["/bin/true"], {"CI": "true"})
    assert calls["stdin"] == subprocess.DEVNULL
    assert calls["env"] == {"CI": "true"}
