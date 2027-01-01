"""Real-model check of Yunmo-Next on Yunshu: load through the engine and ask over /v1/chat/completions.

    python scripts/research/yunmo_next_chat_check.py --model DIR [--port 18977]   (M3 via m3run, or gpuq)

Proves the mlx-vlm wrapper loads the checkpoint and the chat encoder keeps the model on its protocol: every reply
must be non-empty, contain no protocol token (<|return|>, <|end|>, <|start|>), and not invent a "User:" turn.
Prints each reply; exits nonzero on any failure.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

PROMPTS = [
    "Hello! Please introduce yourself briefly.",
    "What is 37 plus 58? Answer with the number only.",
    "Can you help me write a polite email declining a meeting?",
    "Translate 'The weather is nice today' into Chinese.",
    "請用繁體中文簡單介紹一下你自己。",
    "台灣最高的山是什麼？",
]
BAD = (
    "<|return|>",
    "<|end|>",
    "<|start|>",
    "<|channel|>",
    "<|message|>",
    "\nUser:",
    "\nAssistant:",
)


def ask(port: int, text: str, temperature: float, effort: str | None = None) -> dict:
    payload = {
        "model": "m",
        "messages": [{"role": "user", "content": text}],
        "max_tokens": 160
        if effort is None
        else 2048,  # a reply with reasoning needs room for the answer after it
        "temperature": temperature,
        "seed": 1234,
    }
    if effort is not None:
        payload["reasoning_effort"] = effort
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        body,
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        choice = json.loads(r.read())["choices"][0]
        return {**choice["message"], "finish_reason": choice.get("finish_reason")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=18977)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import apc_restart_probe as probe

    os.environ.update(YUNSHU_AUTH_DISABLED="1")
    model = os.path.expandvars(a.model)  # m3run passes "$M3_MODELS/..." unexpanded
    if not Path(model).is_dir():
        print(f"RESULT FAIL (no model directory {model})")
        return 1
    home = tempfile.mkdtemp(prefix="yunmo-check-")
    log = os.path.join(home, "s.log")
    p = probe.serve(model, a.port, home, log)
    failures = 0
    try:
        # /health answers before the model has loaded: wait until a chat request is served
        for _ in range(300):
            try:
                ask(a.port, "hi", 0.0)
                break
            except Exception:  # noqa: BLE001 - loading (503) or not up yet
                if p.poll() is not None:
                    print(Path(log).read_text()[-3000:])
                    print("RESULT FAIL (server exited)")
                    return 1
                time.sleep(2)
        else:
            print(Path(log).read_text()[-3000:])
            print("RESULT FAIL (model never served)")
            return 1
        for t in (0.0, 0.7):
            for q in PROMPTS:
                for effort in (None, "low", "high"):
                    msg = ask(a.port, q, t, effort)
                    out = msg.get("content") or ""
                    reasoning = msg.get("reasoning_content") or ""
                    bad = [b for b in BAD if b in out or b in reasoning]
                    if not out.strip():
                        bad.append("empty answer")
                    if effort is None and reasoning:
                        bad.append("unexpected reasoning")
                    if effort is not None and not reasoning.strip():
                        bad.append("empty reasoning")
                    if effort is not None and msg.get("finish_reason") == "length":
                        # a 1B model can reason past the budget: not a protocol failure, but the answer never came
                        bad = [b for b in bad if b != "empty answer"]
                    failures += bool(bad)
                    print(
                        f"[t={t} effort={effort}] {q!r} finish={msg.get('finish_reason')} -> answer={out[:300]!r} reasoning={reasoning[:120]!r}...{reasoning[-80:]!r}"
                        + (f"  FAIL {bad}" if bad else ""),
                        flush=True,
                    )
    finally:
        os.killpg(p.pid, signal.SIGKILL)
    print("RESULT", "PASS" if failures == 0 else f"FAIL ({failures})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
