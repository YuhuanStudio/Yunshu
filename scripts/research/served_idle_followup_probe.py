"""Idle follow-up memory probe: a fresh `yunshu serve`, then short requests with an idle gap (> the 30 s trim) between them.

Runs INSIDE a gpuq job:  served_idle_followup_probe.py MODEL [--port 18994] [--idle-s 36] [--rounds 3]
Prints one JSON line per step: /v1/yunshu/memory active / cache / peak / footprint (GiB) and the owners, kill -9 on exit.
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
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402

BIN = f"{host.MAIN_CHECKOUT}/.venv/bin/yunshu"
GIB = 1 << 30


def gib(j: dict) -> dict:
    mlx, proc = j.get("mlx") or {}, j.get("process") or {}
    return {
        "active": round((mlx.get("active_bytes") or 0) / GIB, 3),
        "cache": round((mlx.get("cache_bytes") or 0) / GIB, 3),
        "peak": round((mlx.get("peak_bytes") or 0) / GIB, 3),
        "footprint": round((proc.get("footprint_bytes") or 0) / GIB, 3),
        "owners": {
            o["kind"]: round((o.get("bytes") or 0) / GIB, 3)
            for o in j.get("owners", [])
            if o.get("bytes")
        },
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--port", type=int, default=18994)
    ap.add_argument("--idle-s", type=float, default=36)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, nargs="+", default=[8])
    ap.add_argument(
        "--long-tokens",
        type=int,
        default=0,
        help="one request of about this many prompt tokens first",
    )
    ap.add_argument(
        "--env", action="append", default=[], help="KEY=VALUE for the server"
    )
    a = ap.parse_args(argv)
    env = {
        k: v
        for k, v in _hermetic.scrub()[0].items()
        if not k.startswith(("ANTHROPIC_", "OPENAI_", "YUNSHU_"))
    }
    env.update(
        HF_HUB_OFFLINE="1",
        NO_PROXY="127.0.0.1",
        PYTHONPATH=str(Path(__file__).resolve().parents[2] / "python"),
    )
    env.update(kv.split("=", 1) for kv in a.env)
    proc = subprocess.Popen(
        [BIN, "serve", "-m", a.model, "--port", str(a.port)],
        env=_hermetic.server_env(declared=env),
        start_new_session=True,
    )
    url = f"http://127.0.0.1:{a.port}"

    def get(path: str) -> dict:
        with urllib.request.urlopen(url + path, timeout=30) as r:
            return json.load(r)

    def say(step: str) -> None:
        print(json.dumps({"step": step, **gib(get("/v1/yunshu/memory"))}), flush=True)

    try:
        t0 = time.time()
        while True:
            if proc.poll() is not None or time.time() - t0 > 900:
                print("server not ready", file=sys.stderr)
                return 2
            try:
                mid = get("/v1/models")["data"][0]["id"]
                break
            except Exception:
                time.sleep(2)
        say("loaded")
        if a.long_tokens:
            text = " ".join(
                f"Record {i}: the sensor reported nominal values."
                for i in range(a.long_tokens // 9)
            )
            lb = {
                "model": mid,
                "messages": [{"role": "user", "content": text + " Say ok."}],
                "max_tokens": 4,
                "temperature": 0,
                "enable_thinking": False,
            }
            lr = urllib.request.Request(
                url + "/v1/chat/completions",
                json.dumps(lb).encode(),
                {"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(lr, timeout=900) as resp:
                print(json.dumps({"long_usage": json.load(resp)["usage"]}), flush=True)
            say("after_long")
            print(
                json.dumps({"apc": get("/v1/yunshu/cache/tiers?entries=50")}),
                flush=True,
            )
        for i in range(a.rounds):
            time.sleep(a.idle_s)
            say(f"idle{i}")
            body = {
                "model": mid,
                "messages": [
                    {"role": "user", "content": f"Reply with one word: ok{i}."}
                ],
                "max_tokens": a.max_tokens[i % len(a.max_tokens)],
                "temperature": 0,
                "enable_thinking": False,
            }
            r = urllib.request.Request(
                url + "/v1/chat/completions",
                json.dumps(body).encode(),
                {"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(r, timeout=300) as resp:
                json.load(resp)
            say(f"after{i}_mt{body['max_tokens']}")
        return 0
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            proc.wait(30)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
