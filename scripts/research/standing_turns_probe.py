"""Warm turns of one conversation at a long context: what the stand-over of the last reply costs.

``--tree`` serves that tree's code. Turn 1 reads ``--context`` words; each later turn adds the last reply and a new
message, half of them at once and half after ``--pause`` seconds. Prints each turn's first-token time and the server's
own ``turn stages`` line."""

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
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import urllib.request

WORDS = ["river", "stone", "cloud", "garden", "window", "paper", "engine", "harbor"]


def words(n: int, seed: int) -> str:
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) for _ in range(n))


def turn(
    url: str, model: str, messages: list, max_tokens: int, background: bool = False
) -> tuple[float, str]:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"}
        | ({"X-Yunshu-Class": "background"} if background else {}),
    )
    t0, ttft, out, at = time.perf_counter(), None, [], []
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            for c in json.loads(line[5:]).get("choices") or []:
                piece = (c.get("delta") or {}).get("content")
                if piece:
                    ttft = ttft or time.perf_counter() - t0
                    at.append(time.perf_counter())
                    out.append(piece)
    if ttft is None:
        raise RuntimeError("a turn gave no text")
    gaps = sorted(b - a for a, b in zip(at, at[1:], strict=False))
    last = at[-1] - at[-2] if len(at) > 1 else 0.0
    end = time.perf_counter() - at[-1]  # from the last text to the end of the stream
    return ttft, "".join(out), (last, gaps[len(gaps) // 2] if gaps else 0.0, end)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tree", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--port", type=int, default=18994)
    p.add_argument("--context", type=int, required=True)
    p.add_argument("--turns", type=int, default=5)
    p.add_argument("--pause", type=float, default=6.0)
    p.add_argument("--background", action="store_true")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    name = os.path.basename(a.model.rstrip("/"))
    env = dict(
        _hermetic.scrub()[0],
        PYTHONPATH=os.path.join(a.tree, "python"),
        YUNSHU_HOME=tempfile.mkdtemp(prefix="st-", dir=a.out),
    )
    log_path = os.path.join(a.out, "server.log")
    url = f"http://127.0.0.1:{a.port}"
    with open(log_path, "w") as log:
        argv = [sys.executable, "-m", "yunshu_cli", "serve", "-m", a.model]
        proc = subprocess.Popen(
            [*argv, "-p", str(a.port)],
            cwd=a.tree,
            env=_hermetic.server_env(declared=env),
            stdout=log,
            stderr=log,
        )
        try:
            for _ in range(600):
                if proc.poll() is not None:
                    raise SystemExit("the server ended; see server.log")
                try:
                    urllib.request.urlopen(url + "/health", timeout=2)
                    break
                except OSError:
                    time.sleep(1)
            messages = [{"role": "user", "content": words(a.context, 1)}]
            results = []
            for i in range(1 + 2 * a.turns):
                pause = a.pause if i > a.turns else 0.0
                time.sleep(pause)
                ttft, text, tail = turn(url, name, messages, 120, a.background)
                print(
                    "tail",
                    i,
                    f"last gap {tail[0] * 1e3:.1f} ms, median gap {tail[1] * 1e3:.1f} ms, end {tail[2] * 1e3:.1f} ms",
                    flush=True,
                )
                results.append((i, pause, round(ttft * 1e3), text[:24]))
                messages += [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": words(60, 10 + i)},
                ]
            for r in results:
                print("turn", r[0], "after", r[1], "s: ttft", r[2], "ms", repr(r[3]))
        finally:
            proc.kill()
            proc.wait()
    for line in open(log_path, errors="replace"):  # noqa: SIM115
        for key in (
            "turn stages:",
            "B639 ",
            "weights may idle",
            "wired",
            "peak ",
            "APC RAM",
            "adopted the",
        ):
            if key in line:
                print(line[11:23], line[line.index(key) :].rstrip()[:400])
                break


if __name__ == "__main__":
    main()
