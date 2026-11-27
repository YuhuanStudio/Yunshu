"""A fake OpenAI-style streaming endpoint for the chat REPL tests (no GPU): scripted answers, recorded requests."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def chunk(
    delta: dict, *, finish: str | None = None, cid: str = "chatcmpl-test"
) -> dict:
    return {
        "id": cid,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def answer(text: str, *, reasoning: str = "", stats: bool = True) -> list[dict]:
    out = []
    if reasoning:
        out += [chunk({"reasoning_content": w + " "}) for w in reasoning.split()]
    out += [chunk({"content": w}) for w in _pieces(text)]
    out.append(chunk({}, finish="stop"))
    if stats:
        out.append(
            {
                "id": "chatcmpl-test",
                "choices": [],
                "usage": {
                    "prompt_tokens": 40,
                    "completion_tokens": 12,
                    "prompt_tokens_details": {"cached_tokens": 32},
                },
                "x_yunshu": {
                    "ttft_ms": 120.0,
                    "decode_tps": 55.5,
                    "prompt_tokens": 40,
                    "completion_tokens": 12,
                    "cached_tokens": 32,
                    "cache": {"tier": "ram", "cached_tokens": 32},
                },
            }
        )
    return out


def _pieces(text: str) -> list[str]:
    return [text[i : i + 6] for i in range(0, len(text), 6)]


class FakeServer:
    """``script`` maps a substring of the last user message to a list of chunks; ``default`` answers the rest."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.cancels: list[dict] = []
        self.script: dict[str, list[dict]] = {}
        self.default: list[dict] = answer("ok")
        self.slow = False  # stream one chunk every 50 ms until the client goes away
        self.disconnected = threading.Event()
        self.models = ["fake-small", "fake-vlm"]
        self.fail_status: int | None = None
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):  # quiet
                pass

            def _json(self, code: int, body: dict) -> None:
                raw = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/v1/models":
                    self._json(200, {"data": [{"id": m} for m in owner.models]})
                else:
                    self._json(404, {"error": {"message": "no"}})

            def do_POST(self):
                body = json.loads(
                    self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}"
                )
                if self.path == "/v1/cancel":
                    owner.cancels.append(body)
                    return self._json(200, {"status": "cancelled"})
                owner.requests.append(body)
                if owner.fail_status:
                    return self._json(
                        owner.fail_status, {"error": {"message": "boom from server"}}
                    )
                last = (body["messages"] or [{"content": ""}])[-1]
                text = (
                    last["content"]
                    if isinstance(last["content"], str)
                    else json.dumps(last["content"])
                )
                chunks = next(
                    (c for k, c in owner.script.items() if k in text), owner.default
                )
                if not body.get("stream"):
                    msg = {
                        "role": "assistant",
                        "content": "".join(
                            c["choices"][0]["delta"].get("content", "")
                            for c in chunks
                            if c["choices"]
                        ),
                    }
                    return self._json(
                        200,
                        {
                            "id": "chatcmpl-test",
                            "choices": [{"message": msg, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
                        },
                    )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    for c in chunks:
                        self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
                        self.wfile.flush()
                        if owner.slow:
                            time.sleep(0.05)
                    while owner.slow:  # never finishes by itself
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        time.sleep(0.05)
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    owner.disconnected.set()
                self.close_connection = True

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self._thread = threading.Thread(
            target=lambda: self.httpd.serve_forever(poll_interval=0.02), daemon=True
        )

    def __enter__(self) -> FakeServer:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.slow = False
        self.httpd.shutdown()
        self.httpd.server_close()
