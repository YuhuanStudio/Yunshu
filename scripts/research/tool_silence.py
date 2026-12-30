"""Longest silence on the wire while a long tool argument is generated, through the real gateway.

Usage: tool_silence.py MODEL_DIR [PORT]. Starts uvicorn, sends a required ``Write`` call on chat,
Messages and Responses, and prints per route the longest gap between any bytes and between
argument pieces. Exit 1 when a route sent no argument piece."""

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)

import json
import os
import subprocess
import sys
import time
import urllib.request

PORT = 18991
BASE = f"http://127.0.0.1:{PORT}"
LOG = os.environ.get("TOOL_SILENCE_LOG", "tool_silence_server.log")
SCHEMA = {
    "type": "object",
    "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
    "required": ["path", "content"],
}
ASK = (
    "Call Write to save /tmp/a.py. The content must be a very long Python module: write "
    "forty different functions with docstrings."
)
MARKS = {
    "chat": ('"arguments": "', '"arguments":"'),
    "messages": ("input_json_delta",),
    "responses": ("response.function_call_arguments.delta",),
}


def requests(model):
    msg = [{"role": "user", "content": ASK}]
    fn = {"name": "Write", "parameters": SCHEMA}
    yield (
        "chat",
        "/v1/chat/completions",
        {
            "model": model,
            "messages": msg,
            "stream": True,
            "max_tokens": 1100,
            "tools": [{"type": "function", "function": fn}],
            "tool_choice": "required",
            "reasoning_effort": "none",
            "logprobs": True,
        },
    )
    yield (
        "messages",
        "/v1/messages",
        {
            "model": model,
            "messages": msg,
            "stream": True,
            "max_tokens": 1100,
            "tools": [{"name": "Write", "input_schema": SCHEMA}],
            "tool_choice": {"type": "any"},
            "thinking": {"type": "disabled"},
        },
    )
    yield (
        "responses",
        "/v1/responses",
        {
            "model": model,
            "input": ASK,
            "stream": True,
            "max_output_tokens": 1100,
            "tools": [{"type": "function", **fn}],
            "tool_choice": "required",
            "reasoning": {"effort": "none"},
        },
    )


def measure(route, path, body):
    req = urllib.request.Request(
        BASE + path, json.dumps(body).encode(), {"content-type": "application/json"}
    )
    last = start = time.monotonic()
    last_piece, gap, piece_gap, pieces, args_chars, end = None, 0.0, 0.0, 0, 0, ""
    at, lines, seen, raw_text = "", 0, [], []
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            now = time.monotonic()
            line = raw.decode()
            if not line.strip():
                continue
            if route == "chat" and line.startswith("data: {"):
                for ch in json.loads(line[6:]).get("choices") or []:
                    for t in (ch.get("logprobs") or {}).get("content") or []:
                        raw_text.append(t["token"])
            if now - last > gap:
                gap, at = (
                    now - last,
                    f"{last - start:.1f}s before: {line.strip()[:120]}",
                )
            last = now
            lines += 1
            if any(m in line for m in MARKS[route]) and '"arguments": ""' not in line:
                if last_piece is not None:
                    piece_gap = max(piece_gap, now - last_piece)
                last_piece, pieces = now, pieces + 1
                args_chars += len(line)
                seen.append(line.strip()[-200:])
            for word in ("finish_reason", "stop_reason", "response.incomplete"):
                if word in line and "null" not in line:
                    end = line.strip()[:160]
    print(
        f"{route}: total {time.monotonic() - start:.1f}s, longest silence {gap:.2f}s, "
        f"argument pieces {pieces}, longest gap between pieces {piece_gap:.2f}s\n  {end}"
        f"\n  longest silence at {at}; lines {lines}, piece bytes {args_chars}; last {seen[-2:]}"
    )
    if raw_text:
        print(f"  raw output: {''.join(raw_text)[:500]!r}")
    return pieces > 0


def main():
    global BASE, PORT
    if len(sys.argv) > 2:
        PORT = int(sys.argv[2])
        BASE = f"http://127.0.0.1:{PORT}"
    model = sys.argv[1]
    env = {**_hermetic.scrub()[0], "YUNSHU_MODEL": model, "PYTHONPATH": "python"}
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "--app-dir", "python",
         "yunshu_gateway.main:app", "--host", "127.0.0.1", "--port", str(PORT)],
        env=_hermetic.server_env(declared=env),
        stdout=open(LOG, "w"),  # noqa: SIM115
        stderr=subprocess.STDOUT,
    )  # fmt: skip
    try:
        for _ in range(600):
            if server.poll() is not None:
                print(open(LOG).read()[-3000:])  # noqa: SIM115
                return 1
            try:
                with urllib.request.urlopen(BASE + "/v1/models", timeout=2) as r:
                    name = json.load(r)["data"][0]["id"]
                break
            except OSError:
                time.sleep(1)
        else:
            return 1
        ok = [measure(*r) for r in requests(name)]
        return 0 if all(ok) else 1
    finally:
        server.kill()


if __name__ == "__main__":
    sys.exit(main())
