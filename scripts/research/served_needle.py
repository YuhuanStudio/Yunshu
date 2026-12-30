"""The stock_needle prompts (same builder, same nonces) sent to a Yunshu server: does the served engine miss the items stock mlx-vlm misses?

Runs INSIDE a gpuq job:  served_needle.py MODEL [--facts 2300] [--items 4] [--nonces a,b,c] [--port 18992]
Starts `yunshu serve`, posts every (nonce, shelf) prompt greedy with thinking off, prints one JSON line per item like stock_needle.
Exit 1 if any answer is wrong, 2 if the server never comes up; the server is killed with kill -9 on every exit.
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

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stock_needle as sn  # noqa: E402

BIN = f"{host.MAIN_CHECKOUT}/.venv/bin/yunshu"


def items(facts: int, n_items: int, nonces: str) -> list[tuple[str, int]]:
    from yunshu_verify.executors.needle import shelves

    return [(nn, s) for nn in nonces.split(",") for s in shelves(facts, n_items)]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--facts", type=int, default=2300)
    ap.add_argument("--items", type=int, default=4)
    ap.add_argument("--nonces", default="stock")
    ap.add_argument("--port", type=int, default=18992)
    ap.add_argument("--ready-s", type=float, default=900)
    a = ap.parse_args(argv)
    from yunshu_verify.executors.identity import facts

    body = facts(a.facts)
    env = {
        k: v
        for k, v in _hermetic.scrub()[0].items()
        if not k.startswith(("ANTHROPIC_", "OPENAI_", "YUNSHU_"))
    }
    env.update(HF_HUB_OFFLINE="1", NO_PROXY="127.0.0.1")
    proc = subprocess.Popen(
        [BIN, "serve", "-m", a.model, "--port", str(a.port)],
        env=_hermetic.server_env(declared=env),
        start_new_session=True,
    )
    url = f"http://127.0.0.1:{a.port}"
    bad = 0
    try:
        t0 = time.time()
        while True:
            if proc.poll() is not None or time.time() - t0 > a.ready_s:
                print("server did not come up", file=sys.stderr)
                return 2
            try:
                with urllib.request.urlopen(url + "/v1/models", timeout=3) as r:
                    mid = json.load(r)["data"][0]["id"]
                break
            except Exception:
                time.sleep(2)
        for nonce, s in items(a.facts, a.items, a.nonces):
            body_json = {
                "model": mid,
                "messages": [
                    {"role": "user", "content": sn.prompt_for(body, s, nonce)}
                ],
                "temperature": 0,
                "max_tokens": 24,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            req = urllib.request.Request(
                url + "/v1/chat/completions",
                json.dumps(body_json).encode(),
                {"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=900) as resp:
                j = json.load(resp)
            reply = j["choices"][0]["message"].get("content") or ""
            ok = sn.correct(s, reply)
            bad += not ok
            print(
                json.dumps(
                    {
                        "nonce": nonce,
                        "shelf": s,
                        "prompt_tokens": j["usage"]["prompt_tokens"],
                        "ok": ok,
                        "reply": reply,
                    }
                ),
                flush=True,
            )
        return 1 if bad else 0
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            proc.wait(30)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
