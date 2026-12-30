#!/usr/bin/env python3
"""How many tokens the next turn reads again although the client sent the reply back unchanged (B-016).

One ``yunshu serve`` of this tree (isolated HOME, loopback). Each conversation asks, appends the reply exactly as it
came, adds the next user turn (or the tool result) and asks again. The prompt of the second request extends what the
first one and its reply put in the cache, so ``first prompt + reply - cache_read`` is what was lost.

    python scripts/research/reply_reuse_probe.py MODEL_DIR --out FILE
"""

from __future__ import annotations

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)

import argparse
import contextlib
import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

TOPICS = [
    "billing",
    "resizer",
    "auth",
    "search",
    "mailer",
    "metrics",
    "config",
    "jobs",
    "audit",
    "limiter",
    "backup",
    "flags",
]
RULE = "Module note {i}: the {topic} service writes one line per request and keeps the last {i} of them."
TOOLS = [
    {
        "name": "Read",
        "description": "Read a file",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    }
]
SHAPES = ("text", "tool", "thinking")


def request(shape: str, topic: str) -> dict:
    system = "\n".join(RULE.format(i=i, topic=topic) for i in range(200))
    ask = {
        "text": f"List three things that can go wrong in the {topic} service, one per line.",
        "tool": f"Read {topic}/README.md before you answer anything about it.",
        "thinking": f"How many log lines does the {topic} service keep after module note 40? Explain briefly.",
    }[shape]
    body = {
        "model": "m",
        "max_tokens": 1500,
        "temperature": 0,
        "system": system,
        "messages": [{"role": "user", "content": ask}],
        "thinking": {"type": "adaptive" if shape == "thinking" else "disabled"},
    }
    if shape == "tool":
        body["tools"] = TOOLS
    return body


def follow_up(body: dict, reply: dict) -> dict:
    calls = [b for b in reply["content"] if b.get("type") == "tool_use"]
    then = (
        [
            {
                "type": "tool_result",
                "tool_use_id": c["id"],
                "content": "Nothing to add.",
            }
            for c in calls
        ]
        if calls
        else "And which of them matters most?"
    )
    return dict(
        body,
        messages=body["messages"]
        + [
            {"role": "assistant", "content": reply["content"]},
            {"role": "user", "content": then},
        ],
    )


def prompt_tokens(usage: dict) -> int:
    return sum(
        usage.get(k) or 0
        for k in (
            "input_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        )
    )


def lost(first: dict, second: dict) -> int:
    """Tokens of the first prompt and its reply that the second request did not read from the cache."""
    return (
        prompt_tokens(first)
        + (first.get("output_tokens") or 0)
        - (second.get("cache_read_input_tokens") or 0)
    )


def summary(rows: list[dict]) -> str:
    lines = []
    for shape in SHAPES:
        cell = [r for r in rows if r["shape"] == shape]
        if cell:
            lines.append(
                f"{shape:9s} n {len(cell)}  lost tokens median {statistics.median(r['lost'] for r in cell):.0f} "
                f"max {max(r['lost'] for r in cell)}  reply median {statistics.median(r['reply'] for r in cell):.0f}"
                f"  lost more than the reply and 64: {sum(r['lost'] > r['reply'] + 64 for r in cell)}"
            )
    return "\n".join(lines)


def post(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url + "/v1/messages",
        data=json.dumps(payload).encode(),
        headers={
            "content-type": "application/json",
            "anthropic-version": "2023-06-01",
        },
    )
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.loads(response.read())


def wait_ready(url: str, proc, secs: int = 240) -> None:
    for _ in range(secs):
        if proc.poll() is not None:
            raise RuntimeError(f"server exited rc={proc.returncode}")
        try:
            urllib.request.urlopen(url + "/health/ready", timeout=2)
            return
        except Exception:  # noqa: BLE001
            time.sleep(1)
    raise RuntimeError("server not ready")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=18997)
    a = ap.parse_args()
    tree = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    # HOME is outside the job's output directory: gpuq stamps every JSON file there
    home = tempfile.mkdtemp(prefix="reuse-home-")
    env = dict(
        _hermetic.scrub()[0],
        HOME=home,
        PYTHONPATH=os.path.join(tree, "python"),
        YUNSHU_AUTH_DISABLED="true",
        HF_HUB_OFFLINE="1",
    )
    log_path = a.out + ".server.log"
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "yunshu_cli", "serve", "--model", a.model]
            + ["--host", "127.0.0.1", "--port", str(a.port), "--no-console"],
            cwd=tree,
            env=_hermetic.server_env(declared=env),
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    url = f"http://127.0.0.1:{a.port}"
    rows: list = []
    try:
        wait_ready(url, proc)
        for shape in SHAPES:
            for topic in TOPICS:
                body = request(shape, topic)
                first = post(url, body)
                if not first.get("content"):
                    raise RuntimeError(f"empty reply: {json.dumps(first)[:300]}")
                second = post(url, follow_up(body, first))
                rows.append(
                    {
                        "shape": shape,
                        "topic": topic,
                        "blocks": [b.get("type") for b in first["content"]],
                        "reply": first["usage"].get("output_tokens") or 0,
                        "lost": lost(first["usage"], second["usage"]),
                        "first": first["usage"],
                        "second": second["usage"],
                    }
                )
                print(f"{shape} {topic}: lost {rows[-1]['lost']}", flush=True)
    finally:
        with contextlib.suppress(Exception):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=1)
    print(summary(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
