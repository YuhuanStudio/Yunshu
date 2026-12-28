"""A loopback MCP server whose every answer a test decides."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class Answer:
    def __init__(
        self,
        body: Any = None,
        status: int = 200,
        headers: dict[str, str] | None = None,
        sse: str | None = None,
    ):
        self.body, self.status, self.headers, self.sse = (
            body,
            status,
            headers or {},
            sse,
        )


def ok(msg: dict, result: Any, **kw) -> Answer:
    return Answer({"jsonrpc": "2.0", "id": msg.get("id"), "result": result}, **kw)


def error(msg: dict, code: int, text: str = "no", data: Any = None, **kw) -> Answer:
    err = {"code": code, "message": text, **({"data": data} if data else {})}
    return Answer({"jsonrpc": "2.0", "id": msg.get("id"), "error": err}, **kw)


class ScriptedMcp:
    """``answer(method, headers, message) -> Answer`` decides; ``seen`` keeps ``(method, headers, message)``. For a
    POST ``method`` is the JSON-RPC method, else the HTTP verb. Header names are lower case."""

    def __init__(self, answer: Callable[[str, dict, dict], Answer | None]):
        self.seen: list[tuple[str, dict, dict]] = []
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _serve(self):
                n = int(self.headers.get("Content-Length") or 0)
                msg = json.loads(self.rfile.read(n) or b"{}")
                heads = {k.lower(): v for k, v in self.headers.items()}
                what = msg.get("method", "reply") if n else self.command
                outer.seen.append((what, heads, msg))
                a = answer(what, heads, msg) or Answer(status=202)
                if a.sse is not None:
                    raw, kind = a.sse.encode(), "text/event-stream"
                elif a.body is not None:
                    raw, kind = json.dumps(a.body).encode(), "application/json"
                else:
                    raw, kind = b"", "text/plain"
                self.send_response(a.status)
                for k, v in a.headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self):
                self._serve()

            def do_GET(self):
                self._serve()

            def do_DELETE(self):
                self._serve()

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/mcp"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def methods(self) -> list[str]:
        return [m for m, _, _ in self.seen]

    def of(self, method: str) -> list[tuple[dict, dict]]:
        return [(h, msg) for m, h, msg in self.seen if m == method]

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def plain_server(
    tools=("echo",), version: str | None = "2025-06-18", sid: str | None = "s1"
):
    """The answers of an ordinary server with sessions."""

    def answer(method, headers, msg):
        heads = {"Mcp-Session-Id": sid} if sid else {}
        if method == "initialize":
            return ok(
                msg, {"protocolVersion": version} if version else {}, headers=heads
            )
        if method == "tools/list":
            return ok(msg, {"tools": [{"name": t} for t in tools]})
        if method == "tools/call":
            return ok(
                msg, {"content": [{"type": "text", "text": msg["params"]["name"]}]}
            )
        return None

    return answer
