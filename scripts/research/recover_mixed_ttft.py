"""Short prompts arriving beside one long prefill (RECOVER conc 15/16/26): TTFT of the shorts and of the long prompt.

One long request (--long-tokens served prompt tokens) starts; --delay seconds later --shorts short requests
(--short-tokens each) arrive together. Every request is a streamed chat completion with an exact served length
(conc_probe.body / prompt_len). Prints one ``RECOVER_MIXED {json}`` line; any incomplete stream is an error.

    recover_mixed_ttft.py --url http://127.0.0.1:PORT --model NAME --out F.jsonl [--long-tokens 131072]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def pct(values: list[float], q: float) -> float:
    """Nearest-rank percentile of a non-empty list."""
    s = sorted(values)
    return s[max(0, math.ceil(q * len(s)) - 1)]


def summarize(rows: list[dict], long_name: str = "L") -> dict:
    """Long-request TTFT plus p50/p95/max TTFT of the other rows; raises when a request has no first token."""
    by = {r["name"]: r for r in rows}
    if long_name not in by:
        raise ValueError("long request missing")
    shorts = [r["ttft"] for r in rows if r["name"] != long_name]
    if not shorts or any(t is None for t in shorts) or by[long_name]["ttft"] is None:
        raise ValueError("a request returned no first token")
    return {
        "long_ttft_s": by[long_name]["ttft"],
        "shorts": len(shorts),
        "short_ttft_p50_s": pct(shorts, 0.5),
        "short_ttft_p95_s": pct(shorts, 0.95),
        "short_ttft_max_s": max(shorts),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--long-tokens", type=int, default=131072)
    ap.add_argument("--short-tokens", type=int, default=1024)
    ap.add_argument("--shorts", type=int, default=7)
    ap.add_argument("--delay", type=float, default=20.0)
    ap.add_argument("--gen", type=int, default=64)
    a = ap.parse_args()
    import conc_probe
    import prompt_len

    tok = prompt_len.load_tokenizer(a.tokenizer or prompt_len.DEFAULT_MODEL)
    plans = [("L", 0.0, a.long_tokens, 900)] + [
        (f"S{i}", a.delay, a.short_tokens, 910 + i) for i in range(a.shorts)
    ]
    rows: list = []
    lock = threading.Lock()
    t_zero = time.perf_counter()
    errors: list[str] = []

    def go(name, delay, ctx, salt):
        b = conc_probe.body(a.model, salt, a.gen, None, True, ctx, tok)
        time.sleep(delay)
        try:
            conc_probe.run_one(a.url, b, name, t_zero, rows, lock, ctx)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{name}: {e!r}")

    threads = [threading.Thread(target=go, args=p) for p in plans]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        print("RECOVER_MIXED_ERROR", errors, flush=True)
        return 1
    res = summarize(rows)
    with a.out.open("a") as f:
        f.write(json.dumps({"summary": res, "rows": rows}) + "\n")
    print("RECOVER_MIXED", json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
