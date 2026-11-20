"""``node_test`` and ``playwright``: the console's own tests as cells, so console items are covered by tests that ran.

``node_test`` runs ``node --test`` on the listed files in ``frontend/`` and, for every ``ui:api/<file>.<function>``
item the cell covers, requires that the function is named in one of those files (a covered function nobody calls in a
test is a FAIL, not a pass by association). ``playwright`` runs one browser spec on one project through ``pnpm``; a
machine without the frontend dependencies reports INFRA, never PASS. A verdict comes from the report: a failed
assertion is FAIL; a missing toolchain, a server or browser that did not start, or no report is INFRA. The child
gets a clean environment (no YUNSHU_* settings).
"""

from __future__ import annotations

import json
import os
import pwd
import re
import shutil
import subprocess
import sys
from typing import Any, cast

from .. import REPO_ROOT
from ..spec import Cell
from . import Ctx, Fail, Outcome, register

FRONTEND = REPO_ROOT / "frontend"
TIMEOUT_S = 600


def _files(cell: Cell) -> list[str]:
    files = cell.params.get("files")
    if not files or not isinstance(files, list):
        raise ValueError("needs a non-empty `files` list (paths under frontend/)")
    return files


def validate_node(cell: Cell) -> None:
    for f in _files(cell):
        if not f.startswith("tests/") or not f.endswith(".test.ts"):
            raise ValueError(f"{f}: node tests live in frontend/tests/*.test.ts")


def validate_playwright(cell: Cell) -> None:
    spec = cell.params.get("spec", "")
    if not spec.startswith("browser/") or not spec.endswith(".spec.ts"):
        raise ValueError("`spec` must be a frontend/browser/*.spec.ts path")
    if cell.params.get("project", "chromium") not in ("chromium", "webkit"):
        raise ValueError("`project` is chromium or webkit")


# Environment the console's tests run in. Built from an allowlist, so a YUNSHU_* setting (or anything the in-process
# fixture set, e.g. YUNSHU_AUTH_DISABLED) never reaches the vite console server the browser cell starts.
ENV_KEYS = ("PATH", "USER", "LANG", "LC_ALL", "TMPDIR")


def child_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """A clean environment for a frontend test: the real HOME (pnpm and the browser cache live there), CI=true so
    pnpm never prompts, and nothing else from this process."""
    home = pwd.getpwuid(os.getuid()).pw_dir
    env = {k: os.environ[k] for k in ENV_KEYS if k in os.environ}
    env.update(HOME=home, CI="true")
    env.update(extra or {})
    return env


def _run(
    cmd: list[str], env: dict[str, str] | None = None
) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=FRONTEND,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
        stdin=subprocess.DEVNULL,  # a prompt must not wait for input: it reads EOF and fails
        env=env if env is not None else child_env(),
    )


# Markers of the toolchain, the browser or a server that never came up: INFRA even when a test also failed.
INFRA_MARKERS = (
    "ERR_PNPM",
    "ERR_MODULE_NOT_FOUND",
    "Cannot find package",
    "Cannot find module",
    "command not found",
    "Executable doesn't exist",
    "browserType.launch",
    "Failed to launch",
    "config.webServer",
    "was not able to start",
    "ERR_CONNECTION_REFUSED",
    "ECONNREFUSED",
)
# What a failed Playwright expect() or a node assertion prints: a check that ran and did not hold.
ASSERT_RE = re.compile(
    r"expect\(|AssertionError|\bExpected\b|\bReceived\b|\bto(Be|Have|Equal|Contain|Match)\w*\("
)


def _infra_marker(text: str) -> str | None:
    return next((m for m in INFRA_MARKERS if m in text), None)


def classify_node(stdout: str, stderr: str, rc: int) -> tuple[str, str]:
    """(``pass`` | ``fail`` | ``infra``, detail) for one ``node --test`` run."""
    out = stdout + stderr
    if rc == 0:
        return "pass", ""
    marker = _infra_marker(out)
    if marker:
        return "infra", f"{marker} (node --test exited {rc})"
    if re.search(r"^\s*(not ok|✖)", out, re.M):
        tail = " | ".join(
            line for line in stdout.splitlines() if line.startswith(("✖", "not ok"))
        )[:400]
        return "fail", f"node --test exited {rc}: {tail}"
    return (
        "infra",
        f"node --test exited {rc} without a failing test: {stderr[-300:] or out[-300:]}",
    )


def _json_report(stdout: str) -> dict | None:
    start = stdout.find("{")
    if start < 0:
        return None
    try:
        return cast("dict[str, Any] | None", json.loads(stdout[start:]))
    except ValueError:
        return None


def _suite_results(suites: list) -> list[dict]:
    found = []
    for suite in suites or []:
        for spec in suite.get("specs", []):
            for test in spec.get("tests", []):
                found.extend(test.get("results", []))
        found.extend(_suite_results(suite.get("suites", [])))
    return found


def classify_playwright(stdout: str, rc: int) -> tuple[str, str]:
    """(``pass`` | ``fail`` | ``infra``, detail) for one Playwright run read from its JSON reporter."""
    report = _json_report(stdout)
    if report is None:
        return "infra", f"no Playwright JSON report (exit {rc}): {stdout[-300:]}"
    stats = report.get("stats", {})
    top = [e.get("message", "") for e in report.get("errors", [])]
    failed = [
        m
        for r in _suite_results(report.get("suites", []))
        if r.get("status") in ("failed", "timedOut", "interrupted")
        for m in [(r.get("error") or {}).get("message", "")]
        + [e.get("message", "") for e in r.get("errors", [])]
        if m
    ]
    if top:
        return "infra", f"playwright reported a global error: {top[0][:300]}"
    marker = _infra_marker("\n".join(failed))
    if marker:
        return "infra", f"{marker}: {failed[0][:300]}"
    if failed and any(ASSERT_RE.search(m) for m in failed):
        return (
            "fail",
            f"exit {rc}, {stats.get('unexpected', 0)} unexpected: {failed[0][:400]}",
        )
    if rc == 0 and stats.get("unexpected", 0) == 0 and stats.get("expected", 0) > 0:
        return "pass", ""
    if rc == 0 and stats.get("expected", 0) == 0:
        return "infra", "no test ran (the spec matched nothing)"
    return (
        "infra",
        f"exit {rc} with no assertion failure: {(failed or [stdout[-300:]])[0][:300]}",
    )


def unreferenced(items, sources: str) -> list[str]:
    """`ui:api/<file>.<function>` items whose function name appears nowhere in the test sources."""
    missing = []
    for it in items:
        fn = it.id.rsplit(".", 1)[-1]
        if it.id.startswith("ui:api/") and not re.search(
            rf"\b{re.escape(fn)}\b", sources
        ):
            missing.append(it.id)
    return missing


def run_node(cell: Cell, ctx: Ctx) -> Outcome | None:
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("node is not installed")
    if not (FRONTEND / "node_modules").exists():
        raise RuntimeError(
            "the frontend dependencies are not installed (pnpm install in frontend/)"
        )
    files = _files(cell)
    sources = "".join((FRONTEND / f).read_text(encoding="utf-8") for f in files)
    missing = unreferenced(ctx.items(cell), sources)
    if missing:
        raise Fail(
            f"{len(missing)} covered functions are named in none of {files}: {missing[:6]}"
        )
    proc = _run([node, "--test", *files], child_env())
    verdict, detail = classify_node(proc.stdout, proc.stderr, proc.returncode)
    if verdict == "infra":
        raise RuntimeError(detail)
    if verdict == "fail":
        raise Fail(detail)
    return Outcome(evidence={"files": files})


def run_playwright(cell: Cell, ctx: Ctx) -> Outcome | None:
    pnpm = shutil.which("pnpm")
    if pnpm is None or not (FRONTEND / "node_modules").exists():
        raise RuntimeError(
            "the frontend dependencies are not installed (pnpm install in frontend/)"
        )
    spec, project = cell.params["spec"], cell.params.get("project", "chromium")
    from .. import target

    env = child_env(
        {
            "PLAYWRIGHT_PORT": str(
                target.free_port()
            ),  # never the resident console's port
            "UV_PROJECT_ENVIRONMENT": sys.prefix,  # vite's openapi step runs in this environment, not a new .venv
            "npm_config_verify_deps_before_run": "false",  # dependencies were checked above; do not install from a test
        }
    )
    proc = _run(
        [
            pnpm,
            "exec",
            "playwright",
            "test",
            spec,
            f"--project={project}",
            "--reporter=json",  # the verdict is read from the report, not from the exit code alone
        ],
        env,
    )
    verdict, detail = classify_playwright(proc.stdout, proc.returncode)
    if "ERR_PNPM" in proc.stdout + proc.stderr and verdict != "pass":
        verdict, detail = (
            "infra",
            f"pnpm could not run in frontend/: {(proc.stdout + proc.stderr)[:200]}",
        )
    where = f"playwright {spec} ({project})"
    if verdict == "infra":
        raise RuntimeError(f"{where}: {detail}")
    if verdict == "fail":
        raise Fail(f"{where}: {detail}")
    return Outcome(evidence={"spec": spec, "project": project})


register("node_test", run_node, validate_node)
register("playwright", run_playwright, validate_playwright)
