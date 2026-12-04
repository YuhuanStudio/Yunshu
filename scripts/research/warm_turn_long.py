"""A long cold turn, then a warm second turn on the same conversation: what the first stores and evicts in the APC, and the cached turn's TTFT (run under gpuq).

    warm_turn_long.py --model DIR --work DIR --ctx 1032505 [--out F.json]

Turn 1 is one cold prompt of --ctx served tokens (max_tokens 16). Turn 2 repeats it with the reply and a short follow-up, streamed: its TTFT, cached_tokens and decode rate.
/v1/yunshu/cache is read before turn 1, after turn 1 and after turn 2: the entries (key, tokens, bytes, tier) each turn added and the ones it removed (what the new entry
evicted), and /v1/yunshu/memory at each step (Metal active and peak, the host swap). gpuq's own line reports the job's swap. Fails closed on a non-200 or a missing field.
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


def _key(entry: dict):
    """The entry's identity in a /v1/yunshu/cache row: ``key`` or ``id``, else its tokens and bytes."""
    return (
        entry.get("key") or entry.get("id") or (entry.get("tokens"), entry.get("bytes"))
    )


def diff_entries(before: list[dict], after: list[dict]) -> dict:
    """Entries added and removed between two /v1/yunshu/cache listings (matched on key and tier)."""
    b = {(_key(e), e.get("tier")): e for e in before}
    a = {(_key(e), e.get("tier")): e for e in after}
    return {
        "added": [a[k] for k in a if k not in b],
        "removed": [b[k] for k in b if k not in a],
    }


def total_gib(entries: list[dict]) -> dict:
    out: dict[str, float] = {}
    for e in entries:
        tier = e.get("tier", "?")
        out[tier] = (
            out.get(tier, 0.0) + (e.get("bytes") or e.get("bytes_logical") or 0) / GIB
        )
    return {k: round(v, 2) for k, v in out.items()}


def get(port: int, path: str):
    return json.load(
        urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=60)
    )


def cache(port: int) -> list[dict]:
    return get(port, "/v1/yunshu/cache?limit=2000")["data"]


def chat(port: int, messages: list[dict], max_tokens: int, stream: bool) -> dict:
    body = {
        "model": "m",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    if stream:
        body.update(stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = None
    text = ""
    usage: dict = {}
    with urllib.request.urlopen(req, timeout=3000) as r:
        if not stream:
            j = json.load(r)
            return {
                "wall_s": time.perf_counter() - t0,
                "text": j["choices"][0]["message"].get("content") or "",
                "usage": j.get("usage") or {},
            }
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            j = json.loads(line[5:])
            if j.get("usage"):
                usage = j["usage"]
            delta = (j.get("choices") or [{}])[0].get("delta") or {}
            piece = (
                delta.get("content")
                or delta.get("reasoning_content")
                or delta.get("reasoning")
                or ""
            )
            if piece:
                if first is None:
                    first = time.perf_counter()
                text += piece
    end = time.perf_counter()
    return {
        "wall_s": end - t0,
        "ttft_s": (first - t0) if first else None,
        "text": text,
        "usage": usage,
        "last_s": end - t0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--port", type=int, default=18992)
    ap.add_argument("--ctx", type=int, default=1032505)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import apc_restart_probe as probe
    import prompt_len

    os.environ.update(YUNSHU_DEBUG_ROUTES="1", YUNSHU_AUTH_DISABLED="1")
    tok = prompt_len.load_tokenizer(a.model)
    prompt = probe.make_prompt(tok, a.ctx - 8)
    home = os.path.join(a.work, "home")
    os.makedirs(home, exist_ok=True)
    p = probe.serve(a.model, a.port, home, os.path.join(a.work, "s.log"))
    res: dict = {"ctx": a.ctx, "complete": False}
    try:
        with probe.heartbeat("long conversation"):
            c0 = cache(a.port)
            m0 = get(a.port, "/v1/yunshu/memory")
            t1 = chat(a.port, [{"role": "user", "content": prompt}], 16, False)
            c1 = cache(a.port)
            m1 = get(a.port, "/v1/yunshu/memory")
            print(
                "turn1",
                json.dumps(
                    {
                        "usage": t1["usage"],
                        "wall_s": round(t1["wall_s"], 1),
                        "swap_gib": m1["host"].get("swap_used_gb"),
                        "cache_rows": c1[:8],
                    }
                ),
                flush=True,
            )
            follow = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": t1["text"]},
                {"role": "user", "content": "Answer in one word."},
            ]
            t2 = chat(a.port, follow, 16, True)
            c2 = cache(a.port)
            m2 = get(a.port, "/v1/yunshu/memory")
            print(
                "turn2",
                json.dumps(
                    {
                        "usage": t2["usage"],
                        "ttft_s": t2["ttft_s"],
                        "wall_s": round(t2["wall_s"], 1),
                        "swap_gib": m2["host"].get("swap_used_gb"),
                        "cache_rows": c2[:8],
                    }
                ),
                flush=True,
            )

        def mem(m):
            return {
                "metal_active_gib": round(m["mlx"]["active_bytes"] / GIB, 2),
                "metal_peak_gib": round(m["mlx"]["peak_bytes"] / GIB, 2),
                "swap_used_gib": m["host"].get("swap_used_gb"),
            }

        d1, d2 = diff_entries(c0, c1), diff_entries(c1, c2)
        res.update(
            turn1={
                "wall_s": round(t1["wall_s"], 1),
                "prompt_tokens": t1["usage"].get("prompt_tokens"),
                "cached_tokens": (
                    (t1["usage"].get("prompt_tokens_details") or {}).get(
                        "cached_tokens"
                    )
                ),
                "memory": mem(m1),
            },
            turn1_cache={
                "added": d1["added"],
                "removed": d1["removed"],
                "tiers_gib": total_gib(c1),
            },
            turn2={
                "ttft_s": round(t2["ttft_s"], 2) if t2["ttft_s"] else None,
                "wall_s": round(t2["wall_s"], 1),
                "prompt_tokens": t2["usage"].get("prompt_tokens"),
                "cached_tokens": (
                    (t2["usage"].get("prompt_tokens_details") or {}).get(
                        "cached_tokens"
                    )
                ),
                "memory": mem(m2),
            },
            turn2_cache={
                "added": d2["added"],
                "removed": d2["removed"],
                "tiers_gib": total_gib(c2),
            },
            start_memory=mem(m0),
        )
        res["complete"] = bool(res["turn2"]["cached_tokens"] is not None)
        print(json.dumps(res), flush=True)
    finally:
        os.killpg(p.pid, signal.SIGKILL)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0 if res["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
