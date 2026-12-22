"""Does a compacted tool loop make the model write its calls as plain text? (H44 GPU check.)

Starts its own server, runs one long task as a Messages tool loop twice, with `compact_20260112` and
without, and counts answers whose text looks like a tool call. Run through gpuq:

    python scripts/research/compaction_tool_calls.py --model DIR --out result.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

TOOL = {
    "name": "read",
    "description": "Read one chapter of the report.",
    "input_schema": {
        "type": "object",
        "properties": {"chapter": {"type": "integer"}},
        "required": ["chapter"],
    },
}
TASK = (
    "Read the report chapter by chapter with the read tool, chapters 1 to {n}, one call per turn. "
    "Do not answer until you have read them all; then list the warehouse code of every chapter."
)
# A call written out as text instead of a tool_use block.
TEXT_CALL = re.compile(
    r"<tool_call>|<function=|\bCalled read with\b|\bread\s*\(\s*\{|\bread\s*\(\s*chapter|"
    r"\"name\"\s*:\s*\"read\""
)
_WORDS = [
    "stock",
    "ledger",
    "supplier",
    "freight",
    "audit",
    "margin",
    "pallet",
    "forecast",
    "invoice",
    "region",
]


def chapter(n: int, words: int) -> str:
    rng = random.Random(n)
    body = " ".join(rng.choice(_WORDS) for _ in range(words))
    return f"Chapter {n}. Warehouse code: W{n:03d}.\n{body}"


def text_call(content: list[dict]) -> bool:
    return any(
        TEXT_CALL.search(b.get("text", "")) for b in content if b.get("type") == "text"
    )


def run_loop(post, *, turns: int, words: int, compact: bool, trigger: int) -> dict:
    """``turns`` chapters through the loop. ``post(body) -> message``; raises on a failed request."""
    messages: list[dict] = [{"role": "user", "content": TASK.format(n=turns)}]
    out = {"compactions": 0, "text_calls": 0, "tool_calls": 0, "plain_turns": 0}
    next_chapter = 1
    while next_chapter <= turns:
        body = {
            "model": "m",
            "max_tokens": 600,
            "temperature": 0,
            "tools": [TOOL],
            "messages": messages,
        }
        if compact:
            body["context_management"] = {
                "edits": [
                    {
                        "type": "compact_20260112",
                        "trigger": {"type": "input_tokens", "value": trigger},
                    }
                ]
            }
        content = post(body)["content"]
        out["compactions"] += sum(b.get("type") == "compaction" for b in content)
        out["text_calls"] += text_call(content)
        messages.append({"role": "assistant", "content": content})
        uses = [b for b in content if b.get("type") == "tool_use"]
        if uses:
            out["tool_calls"] += len(uses)
            results = []
            for use in uses:
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": use["id"],
                        "content": chapter(next_chapter, words),
                    }
                )
                next_chapter += 1
            messages.append({"role": "user", "content": results})
        else:
            out["plain_turns"] += 1
            if out["plain_turns"] > turns // 2:
                out["stopped_early_at"] = next_chapter
                break
            messages.append(
                {"role": "user", "content": f"Go on: read chapter {next_chapter}."}
            )
    return out


def verdict(compacted: dict, control: dict) -> int:
    """Nonzero when compaction made the model write more calls out as text."""
    more = compacted["text_calls"] > control["text_calls"]
    if more:
        print(
            f"written-out calls: {compacted['text_calls']} with compaction, "
            f"{control['text_calls']} without",
            flush=True,
        )
    return 1 if more else 0


def _request(url: str, body: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        url,
        data=data,
        headers={"content-type": "application/json", "anthropic-version": "2023-06-01"},
    )
    with urllib.request.urlopen(req, timeout=900) as resp:
        return json.loads(resp.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=18997)
    ap.add_argument("--turns", type=int, default=20)
    ap.add_argument("--words", type=int, default=7000)
    ap.add_argument("--trigger", type=int, default=50000)
    args = ap.parse_args()
    home = tempfile.mkdtemp(prefix="s87-home-", dir=os.path.dirname(args.out))
    env = {
        **os.environ,
        "HOME": home,
        "YUNSHU_MODEL": args.model,
        "YUNSHU_AUTH_DISABLED": "true",
    }
    base = f"http://127.0.0.1:{args.port}"
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "yunshu_gateway.main:app",
            "--port",
            str(args.port),
        ],
        env=env,
        start_new_session=True,
    )
    try:
        for _ in range(600):
            if server.poll() is not None:
                raise SystemExit("the server exited during startup")
            try:
                _request(f"{base}/health/ready")
                break
            except (urllib.error.URLError, ConnectionError):
                time.sleep(1)
        else:
            raise SystemExit("the server was not ready in 600 s")

        def post(body):
            return _request(f"{base}/v1/messages", body)

        result = {"model": args.model, "turns": args.turns, "trigger": args.trigger}
        for name, compact in (("compacted", True), ("control", False)):
            result[name] = run_loop(
                post,
                turns=args.turns,
                words=args.words,
                compact=compact,
                trigger=args.trigger,
            )
            print(name, json.dumps(result[name]), flush=True)
            with open(args.out, "w") as fh:
                json.dump(result, fh, indent=2)
            if compact and result[name]["compactions"] < 3:
                print("fewer than 3 compactions: the check did not engage", flush=True)
                return 1
        return verdict(result["compacted"], result["control"])
    finally:
        os.killpg(server.pid, signal.SIGKILL)


if __name__ == "__main__":
    sys.exit(main())
