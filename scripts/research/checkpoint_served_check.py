"""One checkpoint served and checked like any model (B-577: before it replaces another; run under gpuq).

    checkpoint_served_check.py --repo CHECKOUT --model DIR --work DIR --out F.json [--audio clip.wav]

Text, a solid red picture it must name, the audio clip it must answer about, an automatic tool call, a second turn that must
reuse the first turn's prefix, and the time to first token and decode rate of a long reply. Each result is recorded; the run
fails (exit 1) when any check does.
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
import importlib.util
import json
import os
import signal
import struct
import subprocess
import sys
import time
import urllib.request
import zlib
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "served", Path(__file__).with_name("qsa_rows_decline_served.py")
)
served = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(served)


def red_png(side: int = 224) -> bytes:
    """A solid red RGB picture."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data))
        )

    row = b"\x00" + b"\xff\x00\x00" * side
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(row * side))
        + chunk(b"IEND", b"")
    )


def post(port: int, body: dict) -> dict:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    return json.load(urllib.request.urlopen(request, timeout=600))


def user(*parts) -> list[dict]:
    return [{"role": "user", "content": parts[0] if len(parts) == 1 else list(parts)}]


def judge(name: str, reply: dict) -> tuple[bool, str]:
    """Whether the reply passes the check ``name``; with what it said."""
    choice = reply["choices"][0]
    text = (choice["message"].get("content") or "").lower()
    calls = choice["message"].get("tool_calls") or []
    cached = (reply["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    if name == "text":
        return "paris" in text, text[:80]
    if name == "picture":
        return "red" in text, text[:80]
    if name == "audio":
        return len(text.split()) >= 3, text[:120]
    if name == "tools":
        said = calls[0]["function"]["arguments"] if calls else text[:80]
        return bool(calls) and "notes.txt" in said, said
    return cached > 0, f"cached_tokens {cached}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--audio")
    args = ap.parse_args(argv)
    work = Path(args.work)
    (work / "home").mkdir(parents=True, exist_ok=True)
    port = served.free_port()
    env = {
        **_hermetic.scrub()[0],
        "HOME": str(work / "home"),
        "PYTHONPATH": str(Path(args.repo) / "python"),
    }
    report: dict = {"model": args.model, "checks": {}}
    with open(work / "server.log", "wb") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "yunshu_cli", "serve", "-m", args.model]
            + ["--port", str(port)],
            env=_hermetic.server_env(declared=env),
            cwd=args.repo,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            started = time.time()
            served.wait_up(proc, port)
            model = served.model_name(port)
            document = served.long_text("reuse", 150)
            picture = "data:image/png;base64," + base64.b64encode(red_png()).decode()
            requests = {
                "text": {"messages": user("What is the capital of France? One word.")},
                "picture": {
                    "messages": user(
                        {"type": "text", "text": "What colour is this? One word."},
                        {"type": "image_url", "image_url": {"url": picture}},
                    )
                },
                "tools": {
                    "messages": user("Read the file notes.txt."),
                    "tools": [served.TOOL],
                },
            }
            if args.audio:
                clip = base64.b64encode(Path(args.audio).read_bytes()).decode()
                requests["audio"] = {
                    "messages": user(
                        {"type": "text", "text": "Write down what is said."},
                        {
                            "type": "input_audio",
                            "input_audio": {"data": clip, "format": "wav"},
                        },
                    )
                }
            requests["prefix"] = {"messages": user(document + " First question.")}
            for name, extra in requests.items():
                body = {"model": model, "max_tokens": 64, "temperature": 0, **extra}
                try:
                    if name == "prefix":
                        first = post(port, body)
                        body["messages"] = body["messages"] + [
                            first["choices"][0]["message"],
                            {"role": "user", "content": "And in one sentence?"},
                        ]
                    ok, said = judge(name, post(port, body))
                except urllib.error.HTTPError as exc:
                    ok, said = False, f"HTTP {exc.code}: {exc.read()[:200]!r}"
                report["checks"][name] = {"ok": ok, "said": said}
                if name == "text":
                    report["first_answer_s"] = round(time.time() - started, 2)
            speed = served.stream(
                port, model, user("Write a long story about a river."), 256
            )
            report["speed"] = served.summarize([speed])
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    report["ok"] = all(c["ok"] for c in report["checks"].values())
    print(json.dumps(report), flush=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
