"""Shared-prefix concurrent cell (SPEC-32): prime one L-token prefix, then C concurrent requests of that prefix plus a
per-request nonce tail. Run under gpuq.

    shared_prefix_conc.py --model DIR --work DIR --ctx 131072 --n 16 [--no-mtp] [--max-tokens 48] [--out F.json]

Protocol (reconstructed from the mlx-serve PR 1692 description, study mlxserve_delta_1213.md section 3):
1. the prefix is one text of --ctx tokens (served length, template included); it is sent once with max_tokens=1 (prime), which stores
   the APC checkpoint;
2. C streamed requests, temperature 0, --max-tokens tokens (min_tokens = max_tokens), each = prefix + a unique nonce tail;
3. per request: server ``x_yunshu.ttft_ms`` (the warm prompt time: restore + suffix prefill), ``cached_tokens``, decode tok/s;
   ``sum_dec`` = sum of the per-request decode tok/s, ``wall_agg`` = all completion tokens over first send to last end;
   median / max warm prompt ms over the C requests; Metal peak and the largest active bytes seen while the cell ran.
A request that does not finish with its tokens, or that was not a prefix hit, fails the run (exit 1): a cold readout is not a warm one.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import json
import os
import signal
import statistics
import sys
import threading
import time
import urllib.request
from pathlib import Path

GIB = 1 << 30
MIN_HIT_FRACTION = 0.9  # a warm request must restore at least this share of its prompt


def summarize(streams: list[dict], t_first_send: float, t_last_end: float) -> dict:
    """Aggregate per-request records. Each: ``ttft_ms`` (server), ``decode_tok_s``, ``tokens``, ``prompt_tokens``, ``cached_tokens``."""
    prompts = [s["ttft_ms"] for s in streams if s.get("ttft_ms") is not None]
    rates = [s["decode_tok_s"] for s in streams if s.get("decode_tok_s")]
    tokens = sum(int(s.get("tokens") or 0) for s in streams)
    wall = t_last_end - t_first_send
    cold = [
        i
        for i, s in enumerate(streams)
        if (s.get("cached_tokens") or 0)
        < MIN_HIT_FRACTION * (s.get("prompt_tokens") or 1)
    ]
    return {
        "n": len(streams),
        "sum_dec": round(sum(rates), 2),
        "wall_agg": round(tokens / wall, 2) if wall > 0 else None,
        "prompt_ms_median": round(statistics.median(prompts), 1) if prompts else None,
        "prompt_ms_max": round(max(prompts), 1) if prompts else None,
        "tokens": tokens,
        "wall_s": round(wall, 2),
        "cold_rows": cold,
    }


def build_prompts(prefix: str, n: int, nonce: str) -> list[str]:
    """Same prefix, a distinct tail per request: the shared part is a strict prefix of every prompt."""
    return [
        f"{prefix}\n\nRequest {nonce}-{i}: reply with a short note about item {i * 7 + 3}."
        for i in range(n)
    ]


def one(port: int, prompt: str, max_tokens: int, timeout: float = 3000) -> dict:
    body = json.dumps(
        {
            "model": "m",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "min_tokens": max_tokens if max_tokens > 1 else 1,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        body,
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    times: list[float] = []
    usage: dict = {}
    xy: dict = {}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                j = json.loads(line[5:])
                xy = j.get("x_yunshu") or xy
                if j.get("usage"):
                    usage = j["usage"]
                    xy = usage.get("x_yunshu") or xy
                d = ((j.get("choices") or [{}])[0]).get("delta") or {}
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    times.append(time.perf_counter())
    except Exception as e:  # noqa: BLE001
        return {"status": None, "error": repr(e)[:200], "t0": t0}
    end = time.perf_counter()
    n = int(usage.get("completion_tokens") or 0)
    rate = (
        (n - 1) / (times[-1] - times[0])
        if n > 1 and len(times) > 1 and times[-1] > times[0]
        else None
    )
    return {
        "status": 200,
        "t0": t0,
        "end": end,
        "tokens": n,
        "decode_tok_s": round(rate, 2) if rate else None,
        "ttft_ms": xy.get("ttft_ms"),
        "client_ttft_ms": round((times[0] - t0) * 1000, 1) if times else None,
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        or xy.get("cached_tokens"),
        "prefill_ms": xy.get("prefill_ms"),
        "cache_tier": (xy.get("cache") or {}).get("tier"),
    }


def memory(port: int) -> dict:
    mem = json.load(
        urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/yunshu/memory", timeout=30)
    )
    m = mem.get("mlx") or {}
    return {
        "active_gib": round((m.get("active_bytes") or 0) / GIB, 2),
        "peak_gib": round((m.get("peak_bytes") or 0) / GIB, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--port", type=int, default=18994)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument(
        "--env", action="append", default=[], help="KEY=VALUE for the server"
    )
    ap.add_argument("--out", default="")
    ap.add_argument(
        "--dry",
        action="store_true",
        help="build and measure the prompts (CPU), no server",
    )
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import apc_restart_probe as probe
    import prompt_len

    os.environ.update(YUNSHU_DEBUG_ROUTES="1", YUNSHU_AUTH_DISABLED="1")
    if a.no_mtp:
        os.environ["YUNSHU_DRAFT"] = "off"
    for kv in a.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    tok = prompt_len.load_tokenizer(a.model)
    prefix = f"shared prefix {a.ctx} " + probe.make_prompt(tok, a.ctx - 128)
    prompts = build_prompts(prefix, a.n, f"{int(time.time()) % 100000}")
    if a.dry:
        print(
            json.dumps(
                {
                    "prefix_chars": len(prefix),
                    "prompts": len(prompts),
                    "distinct": len(set(prompts)),
                    "served_label": a.ctx,
                }
            )
        )
        return 0
    home = os.path.join(a.work, "home")
    os.makedirs(home, exist_ok=True)
    p = probe.serve(a.model, a.port, home, os.path.join(a.work, "s.log"))
    result: dict = {
        "ctx": a.ctx,
        "n": a.n,
        "mtp": not a.no_mtp,
        "max_tokens": a.max_tokens,
        "complete": False,
    }
    stop = threading.Event()
    seen = {"active_gib": 0.0}

    def sample() -> None:
        while not stop.wait(0.5):
            with contextlib.suppress(Exception):
                seen["active_gib"] = max(
                    seen["active_gib"], memory(a.port)["active_gib"]
                )

    try:
        with probe.heartbeat("shared-prefix cell"):
            t = time.perf_counter()
            prime = one(a.port, prompts[0], 1)
            result["prime"] = {**prime, "wall_s": round(time.perf_counter() - t, 1)}
            if prime.get("status") != 200:
                raise SystemExit(f"prime failed: {prime}")
            time.sleep(2)  # the end-of-row checkpoint store is write-behind
            result["after_prime"] = memory(a.port)
            sampler = threading.Thread(target=sample, daemon=True)
            sampler.start()
            with cf.ThreadPoolExecutor(a.n) as ex:
                res = list(ex.map(lambda q: one(a.port, q, a.max_tokens), prompts))
            stop.set()
            sampler.join(2)
        result["after_cell"] = memory(a.port)
        result["active_max_gib"] = seen["active_gib"]
        ok = [s for s in res if s.get("status") == 200]
        result["streams"] = [
            {k: v for k, v in s.items() if k not in ("t0", "end")} for s in res
        ]
        if ok:
            result.update(
                summarize(ok, min(s["t0"] for s in res), max(s["end"] for s in ok))
            )
        short = [s for s in ok if (s.get("tokens") or 0) < a.max_tokens]
        result["failures"] = [s for s in res if s.get("status") != 200] + short
        result["complete"] = (
            not result["failures"] and len(ok) == a.n and not result.get("cold_rows")
        )
        print(json.dumps(result), flush=True)
    finally:
        stop.set()
        os.killpg(p.pid, signal.SIGKILL)
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1))
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
