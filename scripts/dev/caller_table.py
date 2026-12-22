"""Who can call what on the engine and the console, derived from the routes in the code.

``routes()`` lists every HTTP and WebSocket route with the permission gates its handler reaches (read from the source,
no handler runs). ``verdict()`` asks the real middleware and gate functions what a caller gets. The test
``tests/unit/test_caller_table.py`` compares the gates with ``caller_gates.json``: a new route, or a changed gate, fails
until the decision is recorded (``--write``). ``--table`` prints the caller table.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import importlib
import inspect
import json
import sys
import textwrap
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
DECISIONS = Path(__file__).with_name("caller_gates.json")

# gate name in the source -> what it asks for
_NAMED = {
    "check_access": "console",
    "check_agent_access": "agent",
    "_require_operator_when_open": "operator-when-open",
    "local_operator": "local",
    "principal_for": "infer",  # the WebSocket routes: their own credential check
}
# the gate functions themselves: named above, not read through (``is_admin`` decides ownership, not access)
_OPAQUE = ("yunshu_gateway.auth_guard", "yunshu_gateway.local_operator")
_ORDER = ("admin", "agent", "console", "operator-when-open", "local", "infer")


def _named(module: Any) -> set[str]:
    """The gate names that mean a gate in ``module`` (``check_access`` elsewhere is a store's ownership check)."""
    console = str(getattr(module, "__name__", "")).startswith("yunshu_console")
    return set(_NAMED) if console else set(_NAMED) - {"check_access"}


def _calls(fn: Any, seen: set, depth: int = 0) -> set[str]:
    fn = inspect.unwrap(fn)
    if fn in seen or depth > 4:
        return set()
    seen.add(fn)
    wrapped: set[str] = set()
    for cell in getattr(fn, "__closure__", None) or ():  # a decorator without ``wraps``
        inner = cell.cell_contents
        if inspect.isfunction(inner) and inner.__module__ not in _OPAQUE:
            wrapped |= _calls(inner, seen, depth + 1)
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    except (OSError, TypeError, SyntaxError):
        return wrapped
    module = inspect.getmodule(fn)
    local = _local_imports(tree, module)
    found: set[str] = wrapped
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name and name.lstrip("_") == "check_permission":
                perm = node.args[1] if len(node.args) > 1 else None
                value = getattr(perm, "value", None)
                found.add("infer" if value == "can_infer" else "admin")
                continue
            if name in _named(module):
                found.add(_NAMED[name])
                continue
        # any function the handler names (called, or handed to a runner), its imports included
        if isinstance(node, ast.Name | ast.Attribute):
            name = node.id if isinstance(node, ast.Name) else node.attr
            if name in _named(module):
                continue
            owner = (
                getattr(module, getattr(node.value, "id", ""), None)
                if isinstance(node, ast.Attribute)
                else None
            )
            target = local.get(name) or getattr(owner or module, name, None)
            if (
                inspect.isfunction(target)
                and str(getattr(target, "__module__", "")).startswith("yunshu")
                and target.__module__ not in _OPAQUE
            ):
                found |= _calls(target, seen, depth + 1)
    return found


def _local_imports(tree: ast.AST, module: Any) -> dict[str, Any]:
    """Names a function imports in its own body (how the routers reach each other without cycles)."""
    out: dict[str, Any] = {}
    package = getattr(module, "__package__", None)
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        name = "." * node.level + (node.module or "")
        try:
            source = importlib.import_module(name, package)
        except ImportError:
            continue
        for alias in node.names:
            out[alias.asname or alias.name] = getattr(source, alias.name, None)
    return out


def gates_of(endpoint: Any, dependant: Any = None) -> str:
    seen: set = set()
    found = _calls(endpoint, seen)
    pending = list(getattr(dependant, "dependencies", ()))
    while pending:  # Depends() on the route or its router
        one = pending.pop()
        pending.extend(one.dependencies)
        if one.call is not None:
            found |= _calls(one.call, seen)
    return "+".join(g for g in _ORDER if g in found) or "none"


def _walk(routes: Any, prefix: str = ""):
    from starlette.routing import Mount

    for route in routes:
        if isinstance(route, Mount):
            yield "MOUNT", prefix + route.path, None, None
            continue
        inner = getattr(route, "original_router", None)
        if inner is not None:  # FastAPI's lazy include
            yield from _walk(inner.routes, prefix + route.include_context.prefix)
            continue
        endpoint = getattr(route, "endpoint", None)
        if endpoint is None:
            continue
        methods = getattr(route, "methods", None)
        if methods is None:
            yield "WS", prefix + route.path, endpoint, None
            continue
        for method in sorted(methods - {"HEAD", "OPTIONS"}):
            yield (
                method,
                prefix + route.path,
                endpoint,
                getattr(route, "dependant", None),
            )


def apps() -> dict[str, Any]:
    from yunshu_console.app import create_app as console
    from yunshu_gateway.main import create_app as engine

    return {
        "engine": engine(),
        "console": console("http://127.0.0.1:8000", poll=False, bind_host="0.0.0.0"),
    }


def routes() -> dict[str, str]:
    """``{"<app> <METHOD> <path>": gates}`` for every route of both processes."""
    out: dict[str, str] = {}
    for name, app in apps().items():
        for method, path, endpoint, dependant in _walk(app.routes):
            if endpoint is None:
                gate = "static"
            elif name == "console" and path == "/{path:path}":
                gate = "proxy"  # the engine decides, on what the console forwards
            else:
                gate = gates_of(endpoint, dependant)
            out[f"{name} {method} {path}"] = gate
    return dict(sorted(out.items()))


# ── what a caller gets ──────────────────────────────────────────────────
LAN, LOCAL = "192.0.2.20", "127.0.0.1"  # RFC 5737: a documentation address
LAN_HOST = "192.0.2.2"  # this machine as a LAN caller names it
CALLERS = {
    # name: (peer address, credential kind)
    "nobody on the LAN": (LAN, None),
    "infer key": (LAN, "infer"),
    "admin key": (LAN, "admin"),
    "browser on this Mac": (LOCAL, None),
    "browser on the LAN": (LAN, None),
}


async def _empty_body() -> dict:
    return {"type": "http.request", "body": b"{}", "more_body": False}


def _request(method: str, path: str, peer: str, secret: str | None, browser: bool):
    from fastapi import Request

    host = f"{LOCAL if peer == LOCAL else LAN_HOST}:8000"
    headers = [(b"host", host.encode())]
    if browser:
        headers.append((b"origin", f"http://{host}".encode()))
    if secret:
        headers.append((b"authorization", f"Bearer {secret}".encode()))
    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "query_string": b"",
        "headers": headers,
        "client": (peer, 50000),
        "server": (peer if peer == LOCAL else LAN_HOST, 8000),
        "app": None,
    }
    return Request(scope, _empty_body)


def verdict(
    gate: str, app: str, method: str, path: str, caller: str, secrets: dict
) -> bool:
    """Whether ``caller`` passes the middleware and the gates of the route (engine or console)."""
    from fastapi import HTTPException

    from yunshu_console.agent.routes import check_agent_access
    from yunshu_console.app import _require_operator_when_open, check_access
    from yunshu_gateway.auth_guard import check_permission
    from yunshu_gateway.middleware.auth import AuthMiddleware

    peer, kind = CALLERS[caller]
    request = _request(method, path, peer, secrets.get(kind), "browser" in caller)
    try:
        if app == "engine":
            response, _key = asyncio.run(AuthMiddleware(None)._admit(request))
            if response is not None:
                return False
        for one in gate.split("+"):
            if one in ("infer", "admin"):
                check_permission(
                    request, "can_infer" if one == "infer" else "can_admin"
                )
            elif one == "console":
                check_access(request)
            elif one == "operator-when-open":
                _require_operator_when_open(request)
            elif one == "agent":
                check_agent_access(request)
    except HTTPException:
        return False
    return True


def through_console(
    gate: str, method: str, path: str, caller: str, secrets: dict
) -> bool:
    """An engine route reached through the console's proxy."""
    from yunshu_console.app import _lend_token, proxy_headers

    peer, kind = CALLERS[caller]
    seen = _request(method, path, peer, secrets.get(kind), "browser" in caller)
    headers = [
        (k.encode("latin-1"), v.encode("latin-1")) for k, v in proxy_headers(seen)
    ]
    if _lend_token(seen, secrets.get("console")):
        headers.append((b"authorization", f"Bearer {secrets['console']}".encode()))
    headers.append((b"host", b"127.0.0.1:8000"))
    forwarded = {
        **seen.scope,
        "headers": headers,
        "client": (LOCAL, 40000),
        "server": (LOCAL, 8000),
    }
    return _judge_engine(forwarded, gate)


def _judge_engine(scope: dict, gate: str) -> bool:
    from fastapi import HTTPException, Request

    from yunshu_gateway.auth_guard import check_permission
    from yunshu_gateway.middleware.auth import AuthMiddleware

    request = Request(scope, _empty_body)
    try:
        response, _key = asyncio.run(AuthMiddleware(None)._admit(request))
        if response is not None:
            return False
        for one in gate.split("+"):
            if one in ("infer", "admin"):
                check_permission(
                    request, "can_infer" if one == "infer" else "can_admin"
                )
    except HTTPException:
        return False
    return True


def table(secrets: dict) -> list[str]:
    """One line per route: yes / no per caller, on the engine port and through the console port."""
    lines = [
        "| route | gates | " + " | ".join(CALLERS) + " |",
        "|---|---|" + "---|" * len(CALLERS),
    ]
    for key, gate in routes().items():
        app, method, path = key.split(" ", 2)
        if method in ("WS", "MOUNT") or path == "/{path:path}":
            continue
        cells = []
        for caller in CALLERS:
            direct = verdict(gate, app, method, path, caller, secrets)
            if app == "engine":
                via = through_console(gate, method, path, caller, secrets)
                cells.append(f"{'Y' if direct else '-'}/{'Y' if via else '-'}")
            else:
                cells.append("Y" if direct else "-")
        lines.append(f"| {app} {method} {path} | {gate} | " + " | ".join(cells) + " |")
    return lines + ws_table(secrets)


def ws_table(secrets: dict) -> list[str]:
    """The WebSocket routes, direct / through the console (``stream_ws._admit``; the Realtime routes apply the same
    credential rule and also take an ephemeral secret minted over HTTP)."""
    from yunshu_console.app import _lend_token
    from yunshu_gateway.routers.stream_ws import _admit

    class Socket:
        def __init__(self, request):
            self.headers, self.scope = request.headers, request.scope
            self.query_params, self.client = request.query_params, request.client

        async def close(self, code=1000):
            pass

    cells = []
    for caller, (peer, kind) in CALLERS.items():
        seen = _request(
            "GET", "/v1/stream", peer, secrets.get(kind), "browser" in caller
        )
        direct = asyncio.run(_admit(Socket(seen)))
        secret = secrets.get(kind)
        if _lend_token(seen, secrets.get("console")):
            secret = secrets["console"]
        forwarded = _request("GET", "/v1/stream", LOCAL, secret, False)
        via = asyncio.run(_admit(Socket(forwarded)))
        cells.append(f"{'Y' if direct else '-'}/{'Y' if via else '-'}")
    return ["| engine WS (all four) | ws | " + " | ".join(cells) + " |"]


def _setup_secrets(state: str) -> dict:
    from yunshu_console import app as console
    from yunshu_gateway.security import key_store

    # where both processes look: HOME is a fresh temporary directory
    store = key_store.configure(Path.home() / ".yunshu" / "keys.json")
    console._KEYS = None
    if state == "open":
        return {}
    secrets = {}
    for kind in ("infer", "admin"):
        secrets[kind] = store.create(kind, [kind])[1]
    secrets["console"] = store.create("console", ["admin"])[1]
    return secrets


def main() -> None:
    import os
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="record the gates")
    parser.add_argument("--table", choices=["keys", "open"])
    args = parser.parse_args()
    os.environ["HOME"] = tempfile.mkdtemp(prefix="caller-table-")
    if args.write:
        DECISIONS.write_text(json.dumps(routes(), indent=1) + "\n")
    elif args.table:
        secrets = _setup_secrets(args.table)
        print("\n".join(table(secrets)))
    else:
        print(json.dumps(routes(), indent=1))


if __name__ == "__main__":
    main()
