"""SPEC-69 part 1 probe: single-stream decode tok/s of one served checkpoint, plus the oMLX decline counters in the server log.

``s69_decode_ab.py MODEL_DIR PORT [--reps N]``: starts a server from the tree the job runs in (never :8000), one warm-up, then N streamed
temp-0 requests of 400 tokens; prints per-rep decode tok/s (after the first token) and a RESULT json. Exits nonzero if any rep returns fewer
than 300 tokens. The server is killed with SIGKILL on every exit. Run twice (base tree, fix tree) under gpuq --quiet and diff.
"""

from __future__ import annotations

import json
import os
import signal
import statistics
import subprocess
import sys
import time
import urllib.request

PROMPT = "Write a long, detailed essay about the history of the printing press, its inventors, and its effect on science."


def stream_rate(base: str, model: str, max_tokens: int) -> tuple[int, float]:
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": PROMPT}],
                "max_tokens": max_tokens,
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    first = last = None
    tokens = 0
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            chunk = json.loads(line[5:])
            if chunk.get("usage"):
                tokens = int(chunk["usage"].get("completion_tokens", tokens))
            if chunk.get("choices") and chunk["choices"][0].get("delta"):
                d = chunk["choices"][0]["delta"]
                if d.get("content") or d.get("reasoning_content"):
                    now = time.perf_counter()
                    first = first or now
                    last = now
    if first is None or last is None or last <= first:
        return tokens, 0.0
    return tokens, (tokens - 1) / (last - first)


def main(argv: list[str]) -> int:
    reps = 3
    if "--reps" in argv:
        i = argv.index("--reps")
        reps = int(argv[i + 1])
        del argv[i : i + 2]
    model, port = argv[0], int(argv[1])
    if not 18990 <= port <= 18999:
        raise SystemExit("port outside 18990-18999")
    base = f"http://127.0.0.1:{port}"
    name = os.path.basename(model.rstrip("/"))
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "yunshu_cli",
            "serve",
            "-m",
            model,
            "--host",
            "127.0.0.1",
            "-p",
            str(port),
        ],
        env=dict(os.environ, YUNSHU_AUTH_DISABLED="1"),
    )
    try:
        end = time.time() + 900
        while True:
            if proc.poll() is not None:
                print("server exited", proc.returncode, flush=True)
                return 3
            if time.time() > end:
                print("server did not come up", flush=True)
                return 4
            try:
                with urllib.request.urlopen(base + "/health", timeout=3) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(2)
        stream_rate(base, name, 64)
        rates = []
        for i in range(reps):
            n, rate = stream_rate(base, name, 400)
            print(f"rep {i}: {n} tokens, {rate:.2f} tok/s", flush=True)
            if n < 300 or rate <= 0:
                print(
                    "RESULT",
                    json.dumps({"ok": False, "rep": i, "tokens": n}),
                    flush=True,
                )
                return 5
            rates.append(rate)
        print(
            "RESULT",
            json.dumps(
                {"ok": True, "tok_s": rates, "median": statistics.median(rates)}
            ),
            flush=True,
        )
        return 0
    finally:
        if proc.poll() is None:
            os.kill(proc.pid, signal.SIGKILL)
        proc.wait()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
