"""APC hit == cold with and without reference checkpoints, on a real model (run under gpuq; one server per mode).

    ref_hit_equals_cold.py --model DIR --work DIR [--ctx 32768] [--max-tokens 48] [--out F.json]

For each mode (``copy``: YUNSHU_APC_REFERENCE_MIN_GB unset, ``reference``: 1e-6) a server starts and answers the same prompt twice (temperature 0, ``max_tokens`` tokens): the first is cold, the
second hits the checkpoint the first stored. The replies of the two requests must be equal in each mode, and the modes must agree (the reference checkpoint changes nothing). Reports cached tokens,
the second request's TTFT and the apc_reference counters read from /v1/yunshu/status. Exits 1 on any difference or when the reference mode did not take a reference checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
import urllib.request
from pathlib import Path


def chat(port: int, prompt: str, max_tokens: int) -> dict:
    body = json.dumps(
        {
            "model": "m",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "logprobs": True,
            "top_logprobs": 0,
        }
    ).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        body,
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=3000) as r:
        j = json.load(r)
    msg = j["choices"][0]["message"]
    lp = [
        round(t["logprob"], 6)
        for t in (j["choices"][0].get("logprobs") or {}).get("content", [])
    ]
    return {
        "text": (msg.get("content") or "")
        + "|"
        + (msg.get("reasoning_content") or msg.get("reasoning") or ""),
        "logprobs": lp,
        "cached": ((j.get("usage") or {}).get("prompt_tokens_details") or {}).get(
            "cached_tokens"
        ),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def same(a: dict, b: dict) -> bool:
    return a["text"] == b["text"] and a["logprobs"] == b["logprobs"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--port", type=int, default=18994)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument(
        "--allow-not-engaged",
        action="store_true",
        help="a family declared reference snapshot: not yet (the 27B): pass when the flag changes nothing (same hits, same replies) and no reference checkpoint is taken",
    )
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import apc_restart_probe as probe
    import prompt_len

    os.environ.update(YUNSHU_DEBUG_ROUTES="1", YUNSHU_AUTH_DISABLED="1")
    tok = prompt_len.load_tokenizer(a.model)
    prompt = probe.make_prompt(tok, a.ctx - 8)
    res: dict = {"ctx": a.ctx, "modes": {}, "complete": False}
    for i, (mode, setting) in enumerate((("copy", None), ("reference", "0.000001"))):
        home = os.path.join(a.work, mode)
        os.makedirs(home, exist_ok=True)
        if setting is None:
            os.environ.pop("YUNSHU_APC_REFERENCE_MIN_GB", None)
        else:
            os.environ["YUNSHU_APC_REFERENCE_MIN_GB"] = setting
        p = probe.serve(a.model, a.port + i, home, os.path.join(a.work, f"{mode}.log"))
        try:
            with probe.heartbeat(mode):
                cold = chat(a.port + i, prompt, a.max_tokens)
                time.sleep(
                    3
                )  # the deferred store of the finished reply runs when the runner idles
                warm = chat(a.port + i, prompt, a.max_tokens)
                status = json.load(
                    urllib.request.urlopen(
                        f"http://127.0.0.1:{a.port + i}/v1/yunshu/status", timeout=30
                    )
                )
        finally:
            os.killpg(p.pid, signal.SIGKILL)
        opt = status.get("optimizations") or {}
        res["modes"][mode] = {
            "cold": cold,
            "warm": warm,
            "hit_equals_cold": same(cold, warm),
            "reference_counters": {
                k: v.get("count")
                for k, v in opt.items()
                if k.startswith("apc_reference")
            },
        }
        print(
            mode,
            json.dumps(
                {
                    k: v
                    for k, v in res["modes"][mode].items()
                    if k not in ("cold", "warm")
                }
            ),
            "cached",
            warm["cached"],
            "warm_s",
            warm["wall_s"],
            flush=True,
        )
    c, r = res["modes"]["copy"], res["modes"]["reference"]
    res["modes_agree"] = same(c["cold"], r["cold"]) and same(c["warm"], r["warm"])
    res["reference_engaged"] = bool(
        r["reference_counters"].get("apc_reference_checkpoint")
    )
    same_hits = (c["warm"]["cached"] or 0) == (r["warm"]["cached"] or 0)
    engaged_ok = res["reference_engaged"] or (a.allow_not_engaged and same_hits)
    res["complete"] = bool(
        c["hit_equals_cold"]
        and r["hit_equals_cold"]
        and res["modes_agree"]
        and engaged_ok
        and (r["warm"]["cached"] or 0) > 0
    )
    print(json.dumps({k: v for k, v in res.items() if k != "modes"}), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0 if res["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
