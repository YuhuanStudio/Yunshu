"""Scripted loopback upstreams for ``http_case`` cells: a search provider, a web page, an MCP server, a tavily-like API.

A cell declares them next to its steps; the executor starts them on ports 18990-18999 (only), thread in this process,
and stops them when the cell ends. The gateway under test is pointed at one with a setting or a request field:

    upstream = [
      {name = "searxng", port = 18991, routes = [
        {method = "GET", path = "/search", json = {results = []}},
        {method = "POST", path = "/mcp", rpc = "tools/list", result = {tools = []}},
        {method = "GET", path = "/page", status = 200, text = "<p>x</p>", content_type = "text/html", delay_s = 0.5},
        {method = "GET", path = "/feed", sse = [{a = 1}, "raw"], done = true},
      ]},
    ]

``port`` is optional; without it the first free port of the range is taken and ``${upstream.<name>}`` (its base URL) is the
only way to reach it from a step. A server setting in ``env`` is fixed at session start, so such a cell names a fixed port.
Every request is recorded (method, path, the JSON-RPC method of its body), and a step's ``upstream_saw`` counts them, so
an outbound call the gateway must not make (an SSRF guard) can fail the cell. A request no route matches is answered 404
and still recorded.
"""

from __future__ import annotations

import contextlib
import http.server
import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

PORTS = range(18990, 19000)  # 18990-18999, nothing else
NAME = re.compile(r"^\w+$")
ROUTE_KEYS = {
    "method",
    "path",
    "status",
    "json",
    "text",
    "sse",
    "delay_s",
    "rpc",
    "result",
    "error",
    "content_type",
    "done",
}
METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE"}


def validate(upstreams, where: str, names_used: set[str] | None = None) -> None:
    """Reject a malformed ``upstream`` list when the spec is loaded (the lint), not when a session runs it."""
    if not isinstance(upstreams, list) or not upstreams:
        raise ValueError(f"{where}: upstream is a non-empty list of {{name, routes}}")
    seen: set[str] = set()
    for n, up in enumerate(upstreams):
        w = f"{where} upstream {n}"
        if not isinstance(up, dict) or set(up) - {"name", "port", "routes"}:
            raise ValueError(f"{w}: takes name, port and routes")
        name = up.get("name")
        if not isinstance(name, str) or not NAME.match(name) or name in seen:
            raise ValueError(f"{w}: name must be a unique word")
        seen.add(name)
        if "port" in up and (
            not isinstance(up["port"], int) or up["port"] not in PORTS
        ):
            raise ValueError(f"{w}: port must be one of 18990-18999")
        routes = up.get("routes")
        if not isinstance(routes, list) or not routes:
            raise ValueError(f"{w}: routes is a non-empty list")
        for r, route in enumerate(routes):
            _validate_route(route, f"{w} route {r}")
    if names_used is not None and not names_used <= seen:
        raise ValueError(
            f"{where}: upstream_saw names {sorted(names_used - seen)} that no upstream declares"
        )


def _validate_route(route, where: str) -> None:
    if not isinstance(route, dict) or set(route) - ROUTE_KEYS:
        raise ValueError(f"{where}: takes {sorted(ROUTE_KEYS)}")
    if route.get("method") not in METHODS or not str(route.get("path", "")).startswith(
        "/"
    ):
        raise ValueError(
            f"{where}: method must be one of {sorted(METHODS)} and path must start with /"
        )
    bodies = [k for k in ("json", "text", "sse") if k in route]
    if "rpc" in route:
        if (
            "json" in route
            or "text" in route
            or "sse" in route
            or ("result" in route) == ("error" in route)
        ):
            raise ValueError(
                f"{where}: rpc takes exactly one of result or error and no other body"
            )
    elif len(bodies) != 1:
        raise ValueError(f"{where}: exactly one body of json, text or sse")
    if "status" in route and (
        not isinstance(route["status"], int) or not 100 <= route["status"] <= 599
    ):
        raise ValueError(f"{where}: status is an HTTP status code")
    if "delay_s" in route and (
        not isinstance(route["delay_s"], (int, float)) or route["delay_s"] < 0
    ):
        raise ValueError(f"{where}: delay_s is a number of seconds >= 0")


@dataclass
class Upstream:
    name: str
    port: int
    routes: list
    requests: list = field(default_factory=list)
    server: Any = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def count(
        self, path: str, method: str | None = None, rpc: str | None = None
    ) -> int:
        return sum(
            1
            for r in self.requests
            if r["path"] == path
            and (method is None or r["method"] == method)
            and (rpc is None or r["rpc"] == rpc)
        )


def _bind(name: str, wanted: int | None, handler) -> tuple[int, Any]:
    ports = [wanted] if wanted is not None else list(PORTS)
    for port in ports:
        try:
            return port, http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
        except OSError:
            continue
    where = f"port {wanted}" if wanted is not None else "any port of 18990-18999"
    raise RuntimeError(f"upstream {name}: {where} is not free (another run holds it)")


def _handler(up: Upstream):
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _answer(self):
            n = int(self.headers.get("content-length") or 0)
            raw = self.rfile.read(n) if n else b""
            path = self.path.split("?", 1)[0]
            rpc_method, rpc_id = None, None
            try:
                body = json.loads(raw) if raw else None
                if isinstance(body, dict):
                    rpc_method, rpc_id = body.get("method"), body.get("id")
            except ValueError:
                pass
            up.requests.append(
                {"method": self.command, "path": path, "rpc": rpc_method}
            )
            route = next(
                (
                    r
                    for r in up.routes
                    if r["method"] == self.command
                    and r["path"] == path
                    and ("rpc" not in r or r["rpc"] == rpc_method)
                ),
                None,
            )
            if route is None:
                return self._send(404, b'{"error": "not found"}', "application/json")
            if route.get("delay_s"):
                time.sleep(float(route["delay_s"]))
            status = route.get("status", 200)
            if "rpc" in route:
                msg = {"jsonrpc": "2.0", "id": rpc_id}
                msg.update(
                    {"result": route["result"]}
                    if "result" in route
                    else {"error": route["error"]}
                )
                return self._send(status, json.dumps(msg).encode(), "application/json")
            if "json" in route:
                return self._send(
                    status, json.dumps(route["json"]).encode(), "application/json"
                )
            if "text" in route:
                return self._send(
                    status,
                    str(route["text"]).encode(),
                    route.get("content_type", "text/plain"),
                )
            chunks = [
                f"data: {e if isinstance(e, str) else json.dumps(e)}\n\n"
                for e in route["sse"]
            ]
            if route.get("done", True):
                chunks.append("data: [DONE]\n\n")
            return self._send(status, "".join(chunks).encode(), "text/event-stream")

        def _send(self, status, data: bytes, ctype: str):
            self.send_response(status)
            self.send_header("content-type", ctype)
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    for verb in METHODS:  # one handler for every verb a route may name (http.server dispatches on do_<VERB>)
        setattr(H, f"do_{verb}", H._answer)
    return H


def start(spec: dict) -> Upstream:
    up = Upstream(name=spec["name"], port=0, routes=list(spec["routes"]))
    port, server = _bind(up.name, spec.get("port"), _handler(up))
    up.port, up.server = port, server
    threading.Thread(
        target=server.serve_forever, daemon=True, name=f"fake-{up.name}"
    ).start()
    return up


def stop(up: Upstream) -> None:
    if up.server is not None:
        up.server.shutdown()
        up.server.server_close()
        up.server = None


@contextlib.contextmanager
def serving(specs: list):
    """Start every declared upstream; yields ``{name: Upstream}``. All are stopped on exit, even after a failure."""
    started: list[Upstream] = []
    try:
        for spec in specs:
            started.append(start(spec))
        yield {u.name: u for u in started}
    finally:
        for u in started:
            stop(u)


def check_saw(saw: dict, ups: dict[str, Upstream]) -> str | None:
    """Judge one ``upstream_saw`` entry; returns the reason it fails, or None."""
    up = ups.get(saw["name"])
    if up is None:
        return f"no upstream named {saw['name']!r}"
    got = up.count(saw["path"], saw.get("method"), saw.get("rpc"))
    what = f" JSON-RPC {saw['rpc']}" if "rpc" in saw else ""
    where = f"upstream {saw['name']} saw {got} request(s){what} to {saw['path']}"
    if "count" in saw and got != saw["count"]:
        return f"{where}, expected exactly {saw['count']}"
    if "min" in saw and got < saw["min"]:
        return f"{where}, expected at least {saw['min']}"
    if "max" in saw and got > saw["max"]:
        return f"{where}, expected at most {saw['max']}"
    return None
