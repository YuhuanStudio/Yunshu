"""Warm-turn attribution: one cold request, then repeats of the same prompt (max_tokens 1, non-stream); prints per repeat
the wall time, usage cached_tokens and the server's x_yunshu latency durations/milestones.

Usage: warm_ttft_probe.py --url U --model M --tokenizer DIR --out F.json [--ctx 300] [--reps 6]"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import httpx

try:
    from . import conc_probe, prompt_len
except ImportError:  # run as a script
    import conc_probe
    import prompt_len


def summarize(rows: list[dict]) -> dict:
    """Median wall_ms and per-key median of the server durations over the warm rows."""
    keys = sorted({k for r in rows for k in (r.get("durations_ms") or {})})
    return {
        "wall_ms": statistics.median(r["wall_ms"] for r in rows),
        "cached_tokens": sorted({r["cached_tokens"] for r in rows}),
        "durations_ms": {
            k: statistics.median(
                r["durations_ms"][k] for r in rows if k in (r.get("durations_ms") or {})
            )
            for k in keys
        },
    }


def check(r) -> None:
    """Raise with the server's error body (a bare HTTPStatusError hides why the request was refused)."""
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:800]}")


def one(url: str, b: dict) -> dict:
    t0 = time.perf_counter()
    r = httpx.post(url + "/v1/chat/completions", json=b, timeout=600)
    wall = (time.perf_counter() - t0) * 1000
    check(r)
    d = r.json()
    lat = (d.get("x_yunshu") or {}).get("latency") or {}
    det = (d.get("usage") or {}).get("prompt_tokens_details") or {}
    return {
        "wall_ms": round(wall, 2),
        "prompt_tokens": d["usage"]["prompt_tokens"],
        "cached_tokens": det.get("cached_tokens", 0),
        "durations_ms": lat.get("durations_ms"),
        "milestones_ms": lat.get("milestones_ms"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=300)
    ap.add_argument("--reps", type=int, default=6)
    a = ap.parse_args()
    tok = prompt_len.load_tokenizer(a.tokenizer)
    b = conc_probe.body(a.model, 300, 1, None, True, a.ctx, tok)
    b["stream"] = False
    b.pop("stream_options", None)
    one(
        a.url, conc_probe.body(a.model, 999, 1, None, True, 64, tok) | {"stream": False}
    )
    cold = one(a.url, b)
    warm = [one(a.url, b) for _ in range(a.reps)]
    out = {"cold": cold, "warm": warm, "summary": summarize(warm)}
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out["summary"], indent=1), flush=True)
    print("cold", cold["wall_ms"], cold["cached_tokens"], flush=True)
    if not all(w["cached_tokens"] > 0 for w in warm):
        raise SystemExit("a warm repeat did not hit the prefix cache")
    print("complete: true", flush=True)


if __name__ == "__main__":
    main()
