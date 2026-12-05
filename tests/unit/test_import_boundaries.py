"""Package boundaries as behaviour (GB13, master scope V0): a subprocess imports every module of one package with the packages it must not
depend on made unimportable, and reports which modules tried. Nothing here reads source text: a module that imports a blocked package at
import time (top level, or through a package ``__init__``) fails the real import and is named with the package it reached for.

Each allowlist is today's violations (file -> blocked top-level package), SHRINK-ONLY: a new violation fails, and so does an entry whose
module no longer reaches for the package (delete it). ``engine -> gateway`` must be EMPTY at release (audit F16). Imports inside a function
body (lazy) are found on the compiled code (the IMPORT_NAME instructions of every code object of the module), not by running the function;
the real-server G10 run (engine blocked from the gateway: load + generate) proves the blocked process still serves.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

PY = Path(__file__).resolve().parents[2] / "python"
ROOT = PY.parent

PROBE = r"""
import importlib, json, pkgutil, sys, traceback
pkg, blocked = sys.argv[1], tuple(sys.argv[2].split(","))
hits = {}

class Blocked(ImportError):
    pass

class Finder:
    def find_spec(self, name, path=None, target=None):
        top = name.split(".")[0]
        if top in blocked:
            f = sys._getframe(1)
            importer = None
            while f is not None:
                g = f.f_globals.get("__name__", "")
                if g.split(".")[0] == pkg:
                    importer = g
                    break
                f = f.f_back
            hits.setdefault(importer or "?", set()).add(top)
            raise Blocked(f"{top} is blocked for {pkg}")
        return None

sys.meta_path.insert(0, Finder())
mod = importlib.import_module(pkg)
names = [pkg] + [m.name for m in pkgutil.walk_packages(mod.__path__, pkg + ".", onerror=lambda n: None)]
import dis, importlib.util

def code_imports(code, out):
    ins_list = list(dis.get_instructions(code))
    for i, ins in enumerate(ins_list):
        # IMPORT_NAME follows LOAD_CONST level, LOAD_CONST fromlist: a relative import (level > 0) stays inside the package
        if ins.opname == "IMPORT_NAME" and i >= 2 and ins_list[i - 2].argval == 0:
            out.add(str(ins.argval).split(".")[0])
    for c in code.co_consts:
        if hasattr(c, "co_code"):
            code_imports(c, out)

for n in names:
    try:
        importlib.import_module(n)
    except BaseException:
        pass
    # imports inside function bodies run only when the function does: read them off the compiled code (IMPORT_NAME), not the source text
    try:
        spec = importlib.util.find_spec(n)
        code = spec.loader.get_code(n) if spec and spec.loader and hasattr(spec.loader, "get_code") else None
    except BaseException:
        code = None
    if code is not None:
        found = set()
        code_imports(code, found)
        for top in found & set(blocked):
            hits.setdefault(n, set()).add(top)
print("RESULT " + json.dumps({k: sorted(v) for k, v in hits.items()}))
"""


def violations(
    pkg: str, blocked: tuple[str, ...], extra_path: tuple[str, ...] = ()
) -> dict[str, list[str]]:  # noqa: C901
    pytest.importorskip("mlx_vlm")
    env_path = ":".join([str(PY), *extra_path])
    r = subprocess.run(
        [sys.executable, "-c", PROBE, pkg, ",".join(blocked)],
        capture_output=True,
        text=True,
        timeout=600,
        env={
            "PYTHONPATH": env_path,
            "PATH": "/usr/bin:/bin",
            "HOME": str(Path.home()),
            "YUNSHU_QUIET_IMPORT": "1",
        },
        cwd=ROOT,
    )
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")]
    assert lines, f"probe printed no result (rc {r.returncode}): {r.stderr[-800:]}"
    return json.loads(lines[-1][7:])  # type: ignore[no-any-return]


def _compare(
    found: dict[str, list[str]], allow: dict[str, list[str]], what: str
) -> None:
    new = {m: v for m, v in found.items() if sorted(set(v) - set(allow.get(m, ())))}
    stale = {m: v for m, v in allow.items() if not set(v) <= set(found.get(m, ()))}
    assert not new, (
        f"{what}: new boundary violation (use the public API of the other package, or move the code): {new}"
    )
    assert not stale, (
        f"{what}: allowlist entries that no longer reach across (delete them): {stale}"
    )


# engine -> gateway: MUST be empty at release (audit F16).
ENGINE_TO_GATEWAY: dict[str, list[str]] = {}
# gateway -> cli: empty (the diagnostics bundle and doctor checks live in yunshu_gateway.diagnostics).
GATEWAY_TO_CLI: dict[str, list[str]] = {}
# verify -> scripts (research / dev scripts imported from the tool): shrinks to zero as CV6 lands.
VERIFY_TO_SCRIPTS: dict[str, list[str]] = {
    "yunshu_verify.compare": ["fullcmp_audit"],
    "yunshu_verify.m3sweep": ["route_checks"],
}


def test_engine_does_not_import_the_gateway() -> None:
    _compare(
        violations("yunshu_engine", ("yunshu_gateway",)),
        ENGINE_TO_GATEWAY,
        "engine -> gateway",
    )


def test_gateway_does_not_import_the_cli() -> None:
    _compare(
        violations("yunshu_gateway", ("yunshu_cli",)), GATEWAY_TO_CLI, "gateway -> cli"
    )


def script_module_names() -> tuple[str, ...]:
    """Top-level names of the scripts under scripts/ (the tool reaches them by putting their directory on sys.path and importing the bare
    module name), minus anything the standard library or an installed distribution already provides under that name."""
    import importlib.util

    names = {"scripts"}
    for p in (ROOT / "scripts").rglob("*.py"):
        if "__pycache__" in p.parts or p.name == "__init__.py":
            continue
        names.add(p.stem)
    out = []
    for n in sorted(names):
        if n in sys.stdlib_module_names or not n.isidentifier():
            continue
        try:
            spec = importlib.util.find_spec(n)
        except (ImportError, ValueError):
            spec = None
        origin = str(getattr(spec, "origin", "") or "")
        if n == "scripts" or spec is None or str(ROOT / "scripts") in origin:
            out.append(n)
    return tuple(out)


def test_verify_does_not_import_scripts() -> None:
    blocked = script_module_names()
    assert "scripts" in blocked and len(blocked) > 20
    _compare(
        violations("yunshu_verify", blocked, (str(ROOT),)),
        VERIFY_TO_SCRIPTS,
        "verify -> scripts",
    )


def test_the_probe_names_a_module_that_reaches_across(tmp_path) -> None:
    pkg = tmp_path / "demo_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "bad.py").write_text("import forbidden_pkg\n")
    (pkg / "good.py").write_text("x = 1\n")
    (tmp_path / "forbidden_pkg").mkdir()
    (tmp_path / "forbidden_pkg" / "__init__.py").write_text("")
    r = subprocess.run(
        [sys.executable, "-c", PROBE, "demo_pkg", "forbidden_pkg"],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(tmp_path), "PATH": "/usr/bin:/bin"},
    )
    out = json.loads(
        next(ln for ln in r.stdout.splitlines() if ln.startswith("RESULT "))[7:]
    )
    assert out == {"demo_pkg.bad": ["forbidden_pkg"]}


def test_the_probe_sees_a_lazy_import_inside_a_function(tmp_path) -> None:
    pkg = tmp_path / "demo2"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "lazy.py").write_text(
        "def f():\n    import forbidden2\n    return forbidden2\n"
    )
    (pkg / "clean.py").write_text('NAME = "forbidden2"  # a string is not an import\n')
    r = subprocess.run(
        [sys.executable, "-c", PROBE, "demo2", "forbidden2"],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(tmp_path), "PATH": "/usr/bin:/bin"},
    )
    out = json.loads(
        next(ln for ln in r.stdout.splitlines() if ln.startswith("RESULT "))[7:]
    )
    assert out == {"demo2.lazy": ["forbidden2"]}


# ---------------------------------------------------------------------------------------------------------------------
# Behaviour leg, gateway with the CLI blocked (G10, CPU only): build the real app and call every parameterless GET route under /v1/yunshu and
# /v1/admin twice in fresh processes, once normally and once with ``yunshu_cli`` unimportable. A route whose answer (status, or an
# exception) changes when the CLI is gone depends on it at request time. Routes that need a path parameter or a body are covered by the
# bytecode scan above. Allowlist (shrink-only): today's routes that break without the CLI. A log line that tries to import the CLI and
# survives (log_ring scrubs inside a guard) is not a break and is not listed.
GATEWAY_ROUTES_NEEDING_CLI: dict[str, list[str]] = {}

ROUTE_PROBE = r"""
import json, os, signal, sys, tempfile

def _alarm(*_):
    raise TimeoutError("route did not answer")

signal.signal(signal.SIGALRM, _alarm)
os.environ["HOME"] = tempfile.mkdtemp(prefix="boundary-home-")

class Finder:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "yunshu_cli":
            raise ImportError(f"{name} is blocked for the gateway")
        return None

if sys.argv[1] == "blocked":
    sys.meta_path.insert(0, Finder())
from fastapi.testclient import TestClient
from yunshu_gateway.main import create_app
app = create_app()
client = TestClient(app, raise_server_exceptions=False)
out = {}
for path, item in sorted(app.openapi()["paths"].items()):
    if "get" not in item or "{" in path or not path.startswith(("/v1/yunshu", "/v1/admin")):
        continue
    signal.alarm(8)  # a route that does not even send its headers
    try:
        # headers only: a streaming route (/v1/yunshu/events, SSE) never ends, so reading its body raced the 8 s alarm and one of the two processes answered TimeoutError (D15: failed in full M3
        # runs under load, passed elsewhere). The status is what the CLI dependency would change; the stream is closed unread.
        with client.stream("GET", path) as resp:
            out[path] = resp.status_code
    except BaseException as exc:
        out[path] = type(exc).__name__
    finally:
        signal.alarm(0)
print("RESULT " + json.dumps(out))
"""


def _route_answers(mode: str) -> dict[str, object]:
    r = subprocess.run(
        [sys.executable, "-c", ROUTE_PROBE, mode],
        capture_output=True,
        text=True,
        timeout=280,
        cwd=ROOT,
        # one import order for both probes, whatever the helper's load
        env={
            "PYTHONPATH": str(PY),
            "PATH": "/usr/bin:/bin",
            "YUNSHU_QUIET_IMPORT": "1",
            "PYTHONHASHSEED": "0",
        },
    )
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")]
    assert lines, (
        f"route probe ({mode}) printed no result (rc {r.returncode}): {r.stderr[-800:]}"
    )
    return json.loads(lines[-1][7:])  # type: ignore[no-any-return]


def test_admin_routes_answer_the_same_with_the_cli_blocked() -> None:
    pytest.importorskip("mlx_vlm")
    # two independent child processes (each imports the whole gateway): run side by side, half the wall time
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_free, f_blocked = (
            pool.submit(_route_answers, "free"),
            pool.submit(_route_answers, "blocked"),
        )
        free, blocked = f_free.result(), f_blocked.result()
    assert len(free) >= 10, (
        f"the probe reached only {len(free)} routes: it is not exercising the admin surface"
    )
    broke = {p: ["yunshu_cli"] for p in free if free[p] != blocked.get(p)}
    _compare(broke, GATEWAY_ROUTES_NEEDING_CLI, "gateway routes -> cli")
