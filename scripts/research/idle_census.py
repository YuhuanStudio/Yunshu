"""Memory attribution on a live server: baseline after load, a ladder of prompts, a census sampled during the last
prompt's prefill, and the ledger + census after idle. Run under gpuq. ``--env K=V`` sets server settings (e.g.
``YUNSHU_VLM_APC_MEMORY_GB=0`` for an APC-off 128K census). Prints one JSON document."""

import argparse
import json
import os
import signal
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import apc_restart_probe as probe  # noqa: E402
import prompt_len  # noqa: E402

GIB = 1 << 30


def get(port, path, timeout=120):
    return json.load(
        urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout)
    )


def ledger(port):
    j = get(port, "/v1/yunshu/memory")
    m = j.get("mlx") or {}
    return {
        "active_gib": round((m.get("active_bytes") or 0) / GIB, 2),
        "peak_gib": round((m.get("peak_bytes") or 0) / GIB, 2),
        "cache_gib": round((m.get("cache_bytes") or 0) / GIB, 2),
        "footprint_gib": round(
            ((j.get("process") or {}).get("footprint_bytes") or 0) / GIB, 2
        ),
        "owners": {
            o["kind"]: round((o.get("bytes") or 0) / GIB, 2)
            for o in j.get("owners", [])
        },
    }


def census(port):
    j = get(port, "/debug/memory-census?min_mib=64", timeout=600)
    return [(h["holder"][:90], round(h["mib"])) for h in (j.get("holders") or [])[:14]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--port", type=int, default=18992)
    ap.add_argument("--ctx", type=int, nargs="+", required=True)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--idle-s", type=float, default=25)
    a = ap.parse_args()
    tok = prompt_len.load_tokenizer(a.model)
    home = os.path.join(a.work, "home")
    os.makedirs(home, exist_ok=True)
    for kv in a.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    os.environ.update(YUNSHU_DEBUG_ROUTES="1", YUNSHU_AUTH_DISABLED="1")
    p = probe.serve(a.model, a.port, home, os.path.join(a.work, "s.log"))
    out = {}
    try:
        out["baseline"] = ledger(a.port)
        out["baseline_census"] = census(a.port)
        samples = []
        for i, n in enumerate(a.ctx):
            last = i == len(a.ctx) - 1
            stop = threading.Event()
            mid = {}

            def poll(stop=stop, mid=mid, last=last):
                t0 = time.time()
                while not stop.wait(3):
                    s = ledger(a.port)
                    samples.append(
                        (round(time.time() - t0), s["active_gib"], s["peak_gib"])
                    )
                    if last and "census" not in mid and time.time() - t0 > a.idle_s:
                        mid["census"] = census(a.port)
                        mid["ledger"] = s

            th = threading.Thread(target=poll, daemon=True)
            th.start()
            r = probe.post(a.port, probe.make_prompt(tok, n), timeout=3000)
            stop.set()
            th.join()
            out[f"after_{n}"] = {"wall": round(r["_wall"], 1), **ledger(a.port)}
            if mid:
                out["during_last"] = mid
        out["samples_last"] = samples[-40:]
        time.sleep(a.idle_s)
        out["idle"] = ledger(a.port)
        out["idle_census"] = census(a.port)
    finally:
        os.killpg(p.pid, signal.SIGKILL)
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
