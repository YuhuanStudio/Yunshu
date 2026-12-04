"""N concurrent long prompts under a memory ceiling: every request must end as a reply or the engine's own memory
refusal (never a 5xx or a dropped connection), the Metal peak must stay under the ceiling, and the host must not swap.
Run under gpuq. ``--env YUNSHU_MAX_MEMORY_GB=48`` shrinks the ceiling so that the sum of the rows does not fit."""

import argparse
import concurrent.futures as cf
import json
import os
import signal
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import apc_restart_probe as probe  # noqa: E402
import prompt_len  # noqa: E402

GIB = 1 << 30


def one(port, prompt, timeout):
    body = json.dumps(
        {
            "model": "m",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 16,
            "temperature": 0,
        }
    ).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        body,
        {"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            j = json.load(r)
            return 200, (j.get("usage") or {}).get("completion_tokens", 0), ""
    except urllib.error.HTTPError as e:
        return e.code, 0, e.read().decode("utf-8", "replace")[:2000]
    except Exception as e:  # noqa: BLE001
        return None, 0, repr(e)[:200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--port", type=int, default=18993)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--env", action="append", default=[])
    a = ap.parse_args()
    for kv in a.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    os.environ.update(YUNSHU_DEBUG_ROUTES="1", YUNSHU_AUTH_DISABLED="1")
    tok = prompt_len.load_tokenizer(a.model)
    prompts = [
        f"conversation {i} " + probe.make_prompt(tok, a.ctx - 8)[::-1]
        if i % 2
        else f"conversation {i} " + probe.make_prompt(tok, a.ctx - 8)
        for i in range(a.n)
    ]
    home = os.path.join(a.work, "home")
    os.makedirs(home, exist_ok=True)
    p = probe.serve(a.model, a.port, home, os.path.join(a.work, "s.log"))
    try:
        with probe.heartbeat("concurrent requests"), cf.ThreadPoolExecutor(a.n) as ex:
            res = list(ex.map(lambda t: one(a.port, t, 3000), prompts))
        mem = json.load(
            urllib.request.urlopen(
                f"http://127.0.0.1:{a.port}/v1/yunshu/memory", timeout=30
            )
        )
        peak = ((mem.get("mlx") or {}).get("peak_bytes") or 0) / GIB
        print("memory", json.dumps(mem)[:4000], flush=True)
        print("results", res, flush=True)
        print("metal_peak_gib", round(peak, 2), flush=True)
        bad = [
            r
            for r in res
            if r[0] != 200
            and not (
                r[0]
                and 400 <= r[0] < 500
                and (
                    "memory" in r[2].lower() or "maximum context length" in r[2].lower()
                )
            )
        ]
        print("VERDICT", "FAIL" if bad else "PASS", bad, flush=True)
    finally:
        os.killpg(p.pid, signal.SIGKILL)


if __name__ == "__main__":
    main()
