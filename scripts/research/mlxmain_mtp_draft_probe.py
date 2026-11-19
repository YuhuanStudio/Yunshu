"""GPUQ-only: does an MTP row draft? Starts one server (ports 18990-18999), sends chat requests, prints spec counters.

    mlxmain_mtp_draft_probe.py --tree DIR --python PY --model DIR [--port 18991] [--draft mtp] [--dry-run]

Exits 1 when no request drafted a token (the 11-19 MLX main finding: cand MTP rows drafted 0, base drafted). The server is
always killed with SIGKILL on exit. --dry-run validates arguments only.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PROMPTS = [
    "Count from 1 to 40 separated by commas.",
    "Write a short Python function that reverses a string, then explain it in two sentences.",
]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tree", type=Path, required=True)
    p.add_argument("--python", required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--port", type=int, default=18991)
    p.add_argument("--draft", default="mtp")
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    return p


def call(url: str, body: dict | None = None, timeout: float = 600) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data, headers={"content-type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    if not 18990 <= a.port <= 18999:
        raise SystemExit("port must be in 18990-18999")
    if a.dry_run:
        print(json.dumps({k: str(v) for k, v in vars(a).items()}))
        return 0
    env = dict(
        os.environ,
        PYTHONPATH=f"{a.tree / 'python'}:{a.tree}",
        PYTHONDONTWRITEBYTECODE="1",
    )
    cmd = [
        a.python,
        "-m",
        "yunshu_cli",
        "serve",
        "-m",
        str(a.model),
        "--host",
        "127.0.0.1",
        "--port",
        str(a.port),
        "--set",
        f"YUNSHU_VLM_DRAFT={a.draft}",
    ]
    a.log.parent.mkdir(parents=True, exist_ok=True)
    with a.log.open("wb") as lf:
        proc = subprocess.Popen(
            cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
    base = f"http://127.0.0.1:{a.port}"
    drafted = 0
    try:
        t0 = time.time()
        while True:
            if proc.poll() is not None:
                print("server exited", proc.returncode, flush=True)
                return 1
            try:
                call(base + "/health/ready", timeout=5)
                break
            except Exception:
                if time.time() - t0 > 600:
                    print("server not ready in 600 s", flush=True)
                    return 1
                time.sleep(3)
        model = call(base + "/v1/models")["data"][0]["id"]
        cells = [(p_, False) for p_ in PROMPTS] + [(PROMPTS[0], True)]
        cells += [
            (
                "Write a Python function that returns the n-th Fibonacci number, with a docstring.",
                "digest",
            )
        ]
        for prompt, lp in cells:
            r = call(
                base + "/v1/chat/completions",
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 96,
                    "temperature": 0,
                    **({"logprobs": True, "top_logprobs": 5} if lp is True else {}),
                    **(
                        {"logprobs": True, "top_logprobs": 0, "enable_thinking": False}
                        if lp == "digest"
                        else {}
                    ),
                },
            )
            spec = (
                (r.get("yunshu") or r.get("metadata") or {}).get("spec")
                if isinstance(r, dict)
                else None
            )
            print(
                json.dumps({"usage": r.get("usage"), "spec": spec, "keys": sorted(r)}),
                flush=True,
            )
        recent = call(base + "/v1/yunshu/requests/recent?limit=8")
        for row in recent["data"]:
            print(
                json.dumps(
                    {
                        "id": row["request_id"],
                        "drafted": (row.get("speculative") or {}).get("drafted"),
                    }
                ),
                flush=True,
            )
        text = json.dumps(recent)
        status = call(base + "/v1/yunshu/status")
        print(
            json.dumps(
                {k: status[k] for k in status if "spec" in k or k == "optimizations"}
            )[:1500],
            flush=True,
        )
        import re

        drafted = sum(int(x) for x in re.findall(r'"spec_drafted": (\d+)', text)) + sum(
            int(x) for x in re.findall(r'"drafted": (\d+)', text)
        )
        print("drafted_total", drafted, flush=True)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    return 0 if drafted else 1


if __name__ == "__main__":
    sys.exit(main())
