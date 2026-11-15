"""``node_test`` and ``playwright``: the console's own tests as cells, so console items are covered by tests that ran.

``node_test`` runs ``node --test`` on the listed files in ``frontend/`` and, for every ``ui:api/<file>.<function>``
item the cell covers, requires that the function is named in one of those files (a covered function nobody calls in a
test is a FAIL, not a pass by association). ``playwright`` runs one browser spec on one project through ``pnpm``; a
machine without the frontend dependencies reports INFRA, never PASS.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys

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


def _run(
    cmd: list[str], env: dict[str, str] | None = None
) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=FRONTEND,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
        env={**os.environ, **(env or {})},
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
    proc = _run([node, "--test", *files])
    if proc.returncode != 0 and "ERR_MODULE_NOT_FOUND" in proc.stdout + proc.stderr:
        raise RuntimeError(
            "a frontend dependency is missing (pnpm install in frontend/)"
        )
    if proc.returncode != 0:
        tail = " | ".join(
            line
            for line in proc.stdout.splitlines()
            if line.startswith(("✖", "not ok"))
        )[:400]
        raise Fail(
            f"node --test exited {proc.returncode}: {tail or proc.stderr[-300:]}"
        )
    return Outcome(evidence={"files": files})


def run_playwright(cell: Cell, ctx: Ctx) -> Outcome | None:
    pnpm = shutil.which("pnpm")
    if pnpm is None or not (FRONTEND / "node_modules").exists():
        raise RuntimeError(
            "the frontend dependencies are not installed (pnpm install in frontend/)"
        )
    spec, project = cell.params["spec"], cell.params.get("project", "chromium")
    from ..target import free_port

    env = {
        "PLAYWRIGHT_PORT": str(free_port()),  # never the resident console's port
        "UV_PROJECT_ENVIRONMENT": sys.prefix,  # vite's openapi step runs in this environment, not a new .venv
        "npm_config_verify_deps_before_run": "false",  # dependencies were checked above; do not install from a test
    }
    proc = _run(
        [
            pnpm,
            "exec",
            "playwright",
            "test",
            spec,
            f"--project={project}",
            "--reporter=line",
        ],
        env,
    )
    out = proc.stdout + proc.stderr
    if proc.returncode != 0 and "ERR_PNPM" in out:
        raise RuntimeError(
            f"pnpm could not run in frontend/: {out[:200]}"
        )  # the toolchain, not the page
    if proc.returncode != 0:
        raise Fail(
            f"playwright {spec} ({project}) exited {proc.returncode}: {out[-400:]}"
        )
    return Outcome(evidence={"spec": spec, "project": project})


register("node_test", run_node, validate_node)
register("playwright", run_playwright, validate_playwright)
