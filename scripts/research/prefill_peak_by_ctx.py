"""Peak memory of one cold long prefill at several contexts, with the APC checkpoint stores on and off (run under gpuq, one server per mode).

    prefill_peak_by_ctx.py --model DIR --work DIR [--ctxs 32768 131072 262144] [--kv-bytes-per-token 20480]

For each mode (stores on, then off through X-Yunshu-Cache-Store: off) a server starts and answers one cold prompt of each context (distinct text, max_tokens 8, ascending
sizes, the cache emptied between modes by the new server). Per request: Metal peak above the active memory before it (the peak counter is read after a reset-free
ascending series, so a later context's peak is its own), less the KV bytes of the prompt = what the gate calls workspace + flush. The difference between the modes at a
context is the flush; the off-mode growth between contexts is the workspace slope in bytes per context token. Fails closed on any non-200 or a missing memory field.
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

GIB = 1 << 30


def mem(port):
    return json.load(
        urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/yunshu/memory", timeout=30)
    )


def request(port, prompt, store):
    body = json.dumps(
        {
            "model": "m",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 8,
            "temperature": 0,
        }
    ).encode()
    headers = {"Content-Type": "application/json"}
    if not store:
        headers["X-Yunshu-Cache-Store"] = "off"
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", body, headers
    )
    t = time.monotonic()
    with urllib.request.urlopen(req, timeout=3000) as r:
        out = json.load(r)
    return out, time.monotonic() - t


def slope(rows):
    """(bytes per context token, intercept bytes) of the line through the first and last (ctx, bytes) rows."""
    (c0, b0), (c1, b1) = rows[0], rows[-1]
    s = (b1 - b0) / (c1 - c0)
    return s, b0 - s * c0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--port", type=int, default=18991)
    ap.add_argument("--ctxs", type=int, nargs="+", default=[32768, 131072, 262144])
    ap.add_argument("--kv-bytes-per-token", type=int, default=20480)
    ap.add_argument("--modes", nargs="+", default=["stores_on", "stores_off"])
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import apc_restart_probe as probe
    import prompt_len

    os.environ.update(YUNSHU_DEBUG_ROUTES="1", YUNSHU_AUTH_DISABLED="1")
    tok = prompt_len.load_tokenizer(a.model)
    res: dict = {
        "kv_bytes_per_token": a.kv_bytes_per_token,
        "modes": {},
        "complete": False,
    }
    for n_mode, (mode, store) in enumerate(
        (("stores_on", True), ("stores_off", False))
    ):
        if mode not in a.modes:
            continue
        home = os.path.join(a.work, mode)
        os.makedirs(home, exist_ok=True)
        p = probe.serve(
            a.model, a.port + n_mode, home, os.path.join(a.work, f"{mode}.log")
        )
        rows = []
        try:
            with probe.heartbeat(mode):
                for i, ctx in enumerate(a.ctxs):
                    text = f"document {mode} {i} " + probe.make_prompt(tok, ctx - 8)
                    before = mem(a.port + n_mode)["mlx"]
                    out, wall = request(a.port + n_mode, text, store)
                    after = mem(a.port + n_mode)["mlx"]
                    n = int((out.get("usage") or {}).get("prompt_tokens") or 0)
                    over = after["peak_bytes"] - max(before["active_bytes"], 0)
                    kv = n * a.kv_bytes_per_token
                    rows.append(
                        {
                            "ctx": n,
                            "wall_s": round(wall, 1),
                            "peak_over_before_gib": round(over / GIB, 2),
                            "kv_gib": round(kv / GIB, 2),
                            "beyond_kv_gib": round((over - kv) / GIB, 2),
                            "peak_gib": round(after["peak_bytes"] / GIB, 2),
                        }
                    )
                    print(mode, rows[-1], flush=True)
        finally:
            os.killpg(p.pid, signal.SIGKILL)
        res["modes"][mode] = rows
    off = [
        (r["ctx"], r["beyond_kv_gib"] * GIB) for r in res["modes"].get("stores_off", [])
    ]
    if len(off) >= 2:
        s, c = slope(off)
        res["workspace_off_mode"] = {
            "bytes_per_context_token": round(s, 1),
            "fixed_gib": round(c / GIB, 2),
        }
    res["complete"] = True
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
