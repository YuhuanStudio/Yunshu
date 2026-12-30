"""The stock_long_recall prompts (same builder, same nonces) sent to a Yunshu server: does the served engine recall what stock mlx-vlm recalls?

Runs INSIDE a gpuq job:  served_long_recall.py MODEL RUNG [--nonces a,b,c] [--port 18992]
Starts `yunshu serve`, sizes each prompt with the model's own tokenizer, posts it greedy (thinking off), prints one JSON line per
nonce with the same fields as stock_long_recall (prompt_sha equals the stock line's when the prompt is the same). Exit 1 if any
answer is wrong, 2 if the server never comes up; the server is killed with kill -9 on every exit.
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
import hashlib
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

sys.path.insert(0, os.path.dirname(__file__))
import stock_long_recall as slr  # noqa: E402

BIN = f"{host.MAIN_CHECKOUT}/.venv/bin/yunshu"


def judge(reply: str, shelf: int) -> dict:
    got, want = slr.first_line_number(reply), slr.expected_volume(shelf)
    return {"expected": want, "got": got, "ok": got == want}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("rung", type=int)
    ap.add_argument("--nonces", default="stock")
    ap.add_argument(
        "--prior",
        type=int,
        default=0,
        help="first send one request at this smaller rung (the ladder's order)",
    )
    ap.add_argument(
        "--facts", type=int, default=0, help="fixed fact count (skips the sizing pass)"
    )
    ap.add_argument("--port", type=int, default=18992)
    ap.add_argument("--ready-s", type=float, default=900)
    ap.add_argument(
        "--env", action="append", default=[], help="NAME=VALUE passed to the server"
    )
    a = ap.parse_args(argv)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)

    def count(p: str) -> int:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": p}],
            add_generation_prompt=True,
            tokenize=True,
            enable_thinking=False,
        )
        return len(ids["input_ids"] if hasattr(ids, "keys") else ids)

    env = {
        k: v
        for k, v in _hermetic.scrub()[0].items()
        if not k.startswith(("ANTHROPIC_", "OPENAI_", "YUNSHU_"))
    }
    env.update(HF_HUB_OFFLINE="1", NO_PROXY="127.0.0.1")
    env.update(e.split("=", 1) for e in a.env)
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
        if a.prior:
            pp, _, pshelf = slr.size_to_budget(count, a.prior - 128, nonce="prior")
            pb = {
                "model": mid,
                "messages": [{"role": "user", "content": pp}],
                "temperature": 0,
                "max_tokens": 24,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            pr = urllib.request.Request(
                url + "/v1/chat/completions",
                json.dumps(pb).encode(),
                {"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(pr, timeout=1500) as resp:
                pj = json.load(resp)
            print(
                json.dumps(
                    {
                        "prior": a.prior,
                        **judge(
                            pj["choices"][0]["message"].get("content") or "", pshelf
                        ),
                    }
                ),
                flush=True,
            )
        for nonce in a.nonces.split(","):
            if a.facts:
                prompt, shelf = slr.build_prompt(a.facts, nonce)
            else:
                prompt, _, shelf = slr.size_to_budget(count, a.rung - 128, nonce=nonce)
            body = {
                "model": mid,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": 24,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            req = urllib.request.Request(
                url + "/v1/chat/completions",
                json.dumps(body).encode(),
                {"Content-Type": "application/json"},
            )
            t1 = time.time()
            with urllib.request.urlopen(req, timeout=1500) as resp:
                j = json.load(resp)
            reply = j["choices"][0]["message"].get("content") or ""
            v = judge(reply, shelf)
            bad += not v["ok"]
            print(
                json.dumps(
                    {
                        "rung": a.rung,
                        "nonce": nonce,
                        "prompt_sha": hashlib.sha1(prompt.encode()).hexdigest()[:10],
                        "prompt_tokens": j["usage"]["prompt_tokens"],
                        "shelf": shelf,
                        **v,
                        "wall_s": round(time.time() - t1, 1),
                        "reply": reply[:60],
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
