"""One greedy tool request against a Yunshu server with logprobs: print the top-1 lead of every step (same shape as stock_chat_greedy --margins).

Runs INSIDE a gpuq job:  served_logprob_margins.py MODEL REQUEST.json [--port 18992]
Starts `yunshu serve`, posts the request (temperature 0, thinking off, top_logprobs 5), kills the server with kill -9.
Exits nonzero if the server never comes up or the reply carries no logprobs.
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


def margins_from(content: list[dict]) -> list[dict]:
    """Per-step {tok, margin, runner_up}: the chosen token's logprob lead over the best other candidate."""
    out = []
    for e in content:
        others = [t for t in e.get("top_logprobs", []) if t["token"] != e["token"]]
        if others:
            best = max(others, key=lambda t: t["logprob"])
            out.append(
                {
                    "tok": e["token"],
                    "margin": round(e["logprob"] - best["logprob"], 4),
                    "runner_up": best["token"],
                }
            )
        else:
            out.append({"tok": e["token"], "margin": None, "runner_up": None})
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("request")
    ap.add_argument("--port", type=int, default=18992)
    ap.add_argument("--max-tokens", type=int, default=120)
    ap.add_argument("--ready-s", type=float, default=900)
    a = ap.parse_args(argv)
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
    try:
        t0 = time.time()
        while True:
            if proc.poll() is not None:
                print("server exited early", file=sys.stderr)
                return 2
            if time.time() - t0 > a.ready_s:
                print("server not ready", file=sys.stderr)
                return 2
            try:
                with urllib.request.urlopen(url + "/v1/models", timeout=3) as r:
                    mid = json.load(r)["data"][0]["id"]
                break
            except Exception:
                time.sleep(2)
        req = json.loads(Path(a.request).read_text())
        body = {
            "model": mid,
            "messages": req["messages"],
            "tools": req.get("tools"),
            "temperature": 0,
            "max_tokens": a.max_tokens,
            "logprobs": True,
            "top_logprobs": 5,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        r = urllib.request.Request(
            url + "/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(r, timeout=600) as resp:
            j = json.load(resp)
        ch = j["choices"][0]
        content = (ch.get("logprobs") or {}).get("content") or []
        if not content:
            print("no logprobs in reply", json.dumps(j)[:500], file=sys.stderr)
            return 3
        print(
            json.dumps(
                {
                    "calls": len(ch["message"].get("tool_calls") or []),
                    "finish": ch["finish_reason"],
                    "tokens": len(content),
                    "margins": margins_from(content),
                    "message": ch["message"],
                },
                ensure_ascii=False,
            )
        )
        return 0
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            proc.wait(30)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
