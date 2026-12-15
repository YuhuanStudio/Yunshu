"""Served cell for SPEC-32 redirect C: row A decodes while request B warm-hits a long SSD-tier checkpoint.

    disk_hit_gap.py --model DIR --work DIR --ctx 131072 [--prefetch 0|1] [--out F.json]   (run under gpuq)

1. a server with YUNSHU_APC_MEMORY_GB=1 (the long checkpoint lives on the SSD tier) and YUNSHU_APC_DISK_PREFETCH=--prefetch;
2. prime: the L-token prefix once (max_tokens=1), wait for the write-behind to land;
3. row A: a short prompt, long streamed reply; once it has produced --warmup chunks, row B (prefix + nonce tail,
   max_tokens=8) is sent;
4. report row A's inter-chunk gaps (median before B, worst overall, worst while B was being admitted) and B's TTFT
   (server x_yunshu.ttft_ms and client), cached tokens and cache tier. B must be an SSD hit (>= 90% cached) or the run fails.
The OS page cache still holds the file the prime wrote: a purge is not available to a worker, so the base arm's read
is a warm read; production's reads were cold. Report that caveat with the numbers.
"""

from __future__ import annotations

import argparse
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


def gap_stats(times: list[float], b_send: float, b_first: float | None) -> dict:
    """Row A's chunk times -> gaps. ``during`` = gaps that end between B's send and B's first token (admission window)."""
    gaps = [(t1 - t0, t1) for t0, t1 in zip(times, times[1:], strict=False)]
    before = [g for g, t in gaps if t < b_send]
    end = b_first if b_first is not None else float("inf")
    # a gap belongs to B's admission when it overlaps [B send, B first token]: the freeze B causes can end after B's
    # first token (B's token is emitted before the stalled neighbours resume)
    during = [g for g, t in gaps if t >= b_send and t - g <= end]
    return {
        "chunks": len(times),
        "gap_median_before_ms": round(statistics.median(before) * 1000, 1)
        if before
        else None,
        "gap_max_before_ms": round(max(before) * 1000, 1) if before else None,
        "gap_max_during_ms": round(max(during) * 1000, 1) if during else None,
        "gap_max_all_ms": round(max(g for g, _ in gaps) * 1000, 1) if gaps else None,
    }


def uncache(root: str) -> int:
    """Rewrite every file under ``root`` through F_NOCACHE descriptors and replace it, so none of its pages is in the OS page
    cache afterwards (a purge needs root). Returns the bytes rewritten: the next read of them is a read from the SSD."""
    import fcntl

    total = 0
    for dirpath, _, names in os.walk(root):
        for name in names:
            src = os.path.join(dirpath, name)
            tmp = src + ".uncache"
            fi = os.open(src, os.O_RDONLY)
            fo = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            try:
                fcntl.fcntl(fi, fcntl.F_NOCACHE, 1)
                fcntl.fcntl(fo, fcntl.F_NOCACHE, 1)
                while chunk := os.read(fi, 16 << 20):
                    os.write(fo, chunk)
                    total += len(chunk)
                os.fsync(fo)
            finally:
                os.close(fi)
                os.close(fo)
            os.replace(tmp, src)
    return total


def stream(
    port: int, prompt: str, max_tokens: int, times: list[float], box: dict
) -> None:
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
    box["t0"] = time.perf_counter()
    usage: dict = {}
    xy: dict = {}
    try:
        with urllib.request.urlopen(req, timeout=3000) as r:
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
        box["status"] = 200
    except Exception as e:  # noqa: BLE001
        box["status"] = None
        box["error"] = repr(e)[:200]
    box["end"] = time.perf_counter()
    box["tokens"] = int(usage.get("completion_tokens") or 0)
    box["ttft_ms"] = xy.get("ttft_ms")
    box["prompt_tokens"] = usage.get("prompt_tokens")
    box["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get(
        "cached_tokens"
    ) or xy.get("cached_tokens")
    box["cache_tier"] = (xy.get("cache") or {}).get("tier")
    box["client_ttft_ms"] = round((times[0] - box["t0"]) * 1000, 1) if times else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--port", type=int, default=18995)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--prefetch", type=int, choices=(-1, 0, 1), default=1)
    ap.add_argument("--a-tokens", type=int, default=900)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--settle-s", type=float, default=40.0)
    ap.add_argument("--out", default="")
    ap.add_argument(
        "--ram2-gb",
        type=float,
        default=0.0,
        help="APC RAM budget (GiB) of the second server, 0 = the engine default; the first server always runs with 1",
    )
    ap.add_argument(
        "--cold",
        action="store_true",
        help="rewrite the cache files through F_NOCACHE before the second server starts: B's restore reads the SSD, not the page cache",
    )
    ap.add_argument(
        "--stacks",
        action="store_true",
        help="second server under serve_stacks.py, signalled every 100 ms while B runs (stack dumps in s2.log)",
    )
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import apc_restart_probe as probe
    import prompt_len

    os.environ.update(YUNSHU_DEBUG_ROUTES="1", YUNSHU_AUTH_DISABLED="1")
    os.environ["YUNSHU_APC_MEMORY_GB"] = "1"
    if a.prefetch >= 0:  # -1: the tree under test has no such setting (main)
        os.environ["YUNSHU_APC_DISK_PREFETCH"] = str(a.prefetch)
    tok = prompt_len.load_tokenizer(a.model)
    prefix = f"shared prefix {a.ctx} " + probe.make_prompt(tok, a.ctx - 128)
    prompt_b = f"{prefix}\n\nRequest {int(time.time()) % 100000}: reply with one word."
    prompt_a = "Write a long, detailed story about a lighthouse keeper. Keep going."
    home = os.path.join(a.work, "home")
    os.makedirs(home, exist_ok=True)
    p = probe.serve(a.model, a.port, home, os.path.join(a.work, "s.log"))
    result: dict = {"ctx": a.ctx, "prefetch": a.prefetch, "complete": False}
    try:
        with probe.heartbeat("disk-hit gap cell"):
            prime: dict = {}
            stream(a.port, prefix, 1, [], prime)
            result["prime"] = {k: v for k, v in prime.items() if k not in ("t0", "end")}
            if prime.get("status") != 200:
                raise SystemExit(f"prime failed: {prime}")
            time.sleep(
                a.settle_s
            )  # the checkpoint reaches the SSD tier (write-behind, RAM budget 1 GiB)
            # restart: the RAM tier is empty afterwards, so B's hit can only come from the SSD tier (the first run of
            # this cell hit the RAM tier in both arms: cache_tier "ram", the SSD read never ran)
            os.killpg(p.pid, signal.SIGKILL)
            p.wait(timeout=60)
            if a.cold:
                result["uncached_bytes"] = uncache(os.path.join(home, ".yunshu"))
            if a.ram2_gb > 0:
                os.environ["YUNSHU_APC_MEMORY_GB"] = str(a.ram2_gb)
            else:
                os.environ.pop("YUNSHU_APC_MEMORY_GB", None)
            p = probe.serve(
                a.model,
                a.port,
                home,
                os.path.join(a.work, "s2.log"),
                launcher=str(Path(__file__).resolve().parent / "serve_stacks.py")
                if a.stacks
                else None,
            )
            a_times: list[float] = []
            a_box: dict = {}
            ta = threading.Thread(
                target=stream, args=(a.port, prompt_a, a.a_tokens, a_times, a_box)
            )
            ta.start()
            end = time.perf_counter() + 600
            while (
                len(a_times) < a.warmup and time.perf_counter() < end and ta.is_alive()
            ):
                time.sleep(0.02)
            b_times: list[float] = []
            b_box: dict = {}
            b_send = time.perf_counter()
            sig_stop = threading.Event()
            if a.stacks:
                server = p

                def _signal() -> None:
                    while not sig_stop.wait(0.1):
                        with contextlib.suppress(OSError):
                            os.kill(server.pid, signal.SIGUSR1)

                threading.Thread(target=_signal, daemon=True).start()
            stream(a.port, prompt_b, 8, b_times, b_box)
            sig_stop.set()
            ta.join(600)
        b_first = b_times[0] if b_times else None
        result["row_a"] = {
            **gap_stats(list(a_times), b_send, b_first),
            "tokens": a_box.get("tokens"),
            "still_decoding_at_b_first": bool(
                b_first and a_times and a_times[-1] > b_first
            ),
        }
        result["row_b"] = {k: v for k, v in b_box.items() if k not in ("t0", "end")}
        warm = (b_box.get("cached_tokens") or 0) >= 0.9 * (
            b_box.get("prompt_tokens") or 1
        ) and b_box.get("cache_tier") == "ssd"
        result["complete"] = (
            b_box.get("status") == 200
            and a_box.get("status") == 200
            and warm
            and result["row_a"]["still_decoding_at_b_first"]
        )
        print(json.dumps(result), flush=True)
    finally:
        os.killpg(p.pid, signal.SIGKILL)
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1))
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
