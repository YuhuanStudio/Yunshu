"""Does a compacted tool loop still work? (H44 GPU check.)

Starts its own server and runs one long task as a Messages tool loop: without compaction first (it proves
that the model calls the tool), then with `compact_20260112`. Both arms are asked for a fact from chapter 1
at the end. A second, short scenario puts a picture in the task and asks about it after two compactions.
Every failed condition is printed with its reason and makes the exit status nonzero. Run through gpuq:

    python scripts/research/compaction_tool_calls.py --model DIR --out result.json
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
import base64
import io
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
    "You have a tool named read. Read chapters 1 to {n} of the report, one chapter per turn: reply with "
    "exactly one call of the read tool and nothing else, and after each result call it for the next "
    "chapter, until chapter {n} has been read. Do not write any text before then. Remember the facts in "
    "the chapters. Start now with chapter 1."
)
SECRET = "ORCHID-7314"
QUESTION = (
    "All chapters are read. What was the vault passphrase stated in chapter 1? Answer with the "
    "passphrase only."
)
PICTURE_QUESTION = "All chapters are read. What is the colour of the picture given with the task? Answer with one word."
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
    fact = f" The vault passphrase is {SECRET}." if n == 1 else ""
    return f"Chapter {n}.{fact}\n{body}"


def red_picture() -> dict:
    """A plain red square as an image block."""
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (224, 224), (220, 20, 20)).save(out, format="PNG")
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": base64.b64encode(out.getvalue()).decode(),
        },
    }


def _said(content: list[dict]) -> str:
    return "".join(b.get("text", "") for b in content if b.get("type") == "text")


def text_call(content: list[dict]) -> bool:
    return bool(TEXT_CALL.search(_said(content)))


def run_loop(
    post,
    *,
    turns: int,
    words: int,
    trigger: int | None,
    question: str,
    picture: dict | None = None,
    log=print,
) -> dict:
    """``turns`` chapters through the loop, then ``question``. ``trigger`` None: no compaction.
    ``post(body) -> message``; raises on a failed request."""
    task = TASK.format(n=turns)
    first = [picture, {"type": "text", "text": task}] if picture else task
    messages: list[dict] = [{"role": "user", "content": first}]
    out: dict = {
        "compactions": 0,
        "text_calls": 0,
        "tool_calls": 0,
        "plain_turns": 0,
        "plain_replies": [],
    }

    def ask() -> list[dict]:
        body = {
            "model": "m",
            "max_tokens": 600,
            "temperature": 0,
            "tools": [TOOL],
            "messages": messages,
        }
        if trigger:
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
        return content

    next_chapter, silent = 1, 0
    while next_chapter <= turns:
        content = ask()
        uses = [b for b in content if b.get("type") == "tool_use"]
        log(
            f"chapter {next_chapter}: {len(uses)} call(s), {out['compactions']} compaction(s)"
        )
        if uses:
            silent = 0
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
            continue
        out["plain_turns"] += 1
        silent += 1
        out["plain_replies"].append(_said(content)[:400])
        log(f"no call, the model said: {out['plain_replies'][-1]!r}")
        if silent >= 4:
            out["stopped_early_at"] = next_chapter
            return out
        messages.append(
            {"role": "user", "content": f"Call read with chapter {next_chapter} now."}
        )
    last = messages[-1]["content"]
    # beside the last results, as one user turn
    messages[-1]["content"] = [*last, {"type": "text", "text": question}]
    out["answer"] = _said(ask())[:400]
    log(f"answer: {out['answer']!r}")
    return out


def check_plain(plain: dict, turns: int) -> list[str]:
    why = []
    if plain["tool_calls"] < turns or plain["plain_turns"] > 2:
        why.append(
            f"without compaction the model did not call the tool once per chapter "
            f"({plain['tool_calls']} calls, {plain['plain_turns']} replies without one): "
            "the check says nothing about compaction"
        )
    elif SECRET not in plain.get("answer", ""):
        why.append(
            "without compaction the passphrase was not answered: the question is too hard"
        )
    return why


def check_compacted(compacted: dict, plain: dict, turns: int) -> list[str]:
    why = []
    if compacted["compactions"] < 4:
        why.append(f"only {compacted['compactions']} compactions, 4 are needed")
    if compacted["tool_calls"] < turns:
        why.append(
            f"with compaction only {compacted['tool_calls']} of {turns} chapters were read with calls"
        )
    if compacted["text_calls"] > plain["text_calls"]:
        why.append(
            f"written-out calls: {compacted['text_calls']} with compaction, "
            f"{plain['text_calls']} without"
        )
    if SECRET not in compacted.get("answer", ""):
        why.append("with compaction the passphrase from chapter 1 was lost")
    return why


def check_picture(run: dict) -> list[str]:
    why = []
    if run["compactions"] < 2:
        why.append(
            f"picture scenario: only {run['compactions']} compactions, 2 are needed"
        )
    if "red" not in run.get("answer", "").lower():
        why.append(
            "picture scenario: the model no longer sees the picture after compaction"
        )
    return why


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
    ap.add_argument("--turns", type=int, default=26)
    ap.add_argument("--words", type=int, default=8500)
    ap.add_argument("--trigger", type=int, default=50000)
    args = ap.parse_args()
    home = tempfile.mkdtemp(prefix="s87-home-", dir=os.path.dirname(args.out))
    env = {
        **_hermetic.scrub()[0],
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
        env=_hermetic.server_env(declared=env),
        start_new_session=True,
    )
    try:
        for _ in range(600):
            if server.poll() is not None:
                raise SystemExit("FAILED: the server exited during startup")
            try:
                _request(f"{base}/health/ready")
                break
            except (urllib.error.URLError, ConnectionError):
                time.sleep(1)
        else:
            raise SystemExit("FAILED: the server was not ready in 600 s")

        def post(body):
            return _request(f"{base}/v1/messages", body)

        def log(line):
            print(line, flush=True)

        result: dict = {
            "model": args.model,
            "turns": args.turns,
            "trigger": args.trigger,
        }

        def arm(name, **kw):
            log(f"== {name}")
            result[name] = run_loop(post, log=log, **kw)
            with open(args.out, "w") as fh:
                json.dump(result, fh, indent=2)
            return result[name]

        shared = {"turns": args.turns, "words": args.words, "question": QUESTION}
        plain = arm("plain", trigger=None, **shared)
        why = check_plain(plain, args.turns)
        if not why:
            compacted = arm("compacted", trigger=args.trigger, **shared)
            why = check_compacted(compacted, plain, args.turns)
            pictured = arm(
                "picture",
                turns=15,
                words=args.words,
                trigger=args.trigger,
                question=PICTURE_QUESTION,
                picture=red_picture(),
            )
            why += check_picture(pictured)
        result["failed"] = why
        with open(args.out, "w") as fh:
            json.dump(result, fh, indent=2)
        for reason in why:
            log(f"FAILED: {reason}")
        if not why:
            log("PASSED")
        return 1 if why else 0
    finally:
        os.killpg(server.pid, signal.SIGKILL)


if __name__ == "__main__":
    sys.exit(main())
