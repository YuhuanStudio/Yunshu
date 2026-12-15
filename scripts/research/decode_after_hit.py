"""Single-row decode tok/s after a long prefix-cache hit (SPEC-32 round 4: the default path must not decode slower after a restore).

    decode_after_hit.py --model DIR --work DIR --ctx 131072 [--prefetch -1|0|1] [--out F.json]   (run under gpuq)

1. server one (APC RAM budget 1 GiB): prime the L-token prefix once, wait for the write-behind to reach the SSD tier;
2. restart with RAM budget --ram2-gb: request 1 = prefix + nonce is an SSD hit (promoted to RAM), request 2 = the same prefix
   with another nonce is a RAM hit; each streams --tokens tokens alone (one row), decode tok/s = (tokens - 1) / (last chunk - first chunk).
The run fails (exit 1) unless request 1 is an SSD hit and request 2 a RAM hit, each >= 90% cached.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path


def decode_tps(tokens: int, first: float | None, last: float | None) -> float | None:
    """Decode tokens per second after the first chunk: (tokens - 1) over the time from the first chunk to the end of the stream."""
    if not first or not last or last <= first or tokens < 2:
        return None
    return round((tokens - 1) / (last - first), 2)


def hit_ok(box: dict, tier: str) -> bool:
    """A request counts as the hit it is meant to be: HTTP 200, >= 90% of the prompt cached, from ``tier``."""
    return (
        box.get("status") == 200
        and (box.get("cached_tokens") or 0) >= 0.9 * (box.get("prompt_tokens") or 1)
        and box.get("cache_tier") == tier
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--port", type=int, default=18996)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--prefetch", type=int, choices=(-1, 0, 1), default=1)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--settle-s", type=float, default=40.0)
    ap.add_argument("--ram2-gb", type=float, default=16.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import apc_restart_probe as probe
    import disk_hit_gap as g
    import prompt_len

    os.environ.update(YUNSHU_DEBUG_ROUTES="1", YUNSHU_AUTH_DISABLED="1")
    os.environ["YUNSHU_APC_MEMORY_GB"] = "1"
    if a.prefetch >= 0:
        os.environ["YUNSHU_APC_DISK_PREFETCH"] = str(a.prefetch)
    tok = prompt_len.load_tokenizer(a.model)
    prefix = f"shared prefix {a.ctx} " + probe.make_prompt(tok, a.ctx - 128)
    stamp = int(time.time()) % 100000
    home = os.path.join(a.work, "home")
    os.makedirs(home, exist_ok=True)
    p = probe.serve(a.model, a.port, home, os.path.join(a.work, "s.log"))
    result: dict = {"ctx": a.ctx, "prefetch": a.prefetch, "complete": False}
    try:
        with probe.heartbeat("decode after hit cell"):
            prime: dict = {}
            g.stream(a.port, prefix, 1, [], prime)
            if prime.get("status") != 200:
                raise SystemExit(f"prime failed: {prime}")
            time.sleep(a.settle_s)
            os.killpg(p.pid, signal.SIGKILL)
            p.wait(timeout=60)
            os.environ["YUNSHU_APC_MEMORY_GB"] = str(a.ram2_gb)
            p = probe.serve(a.model, a.port, home, os.path.join(a.work, "s2.log"))
            ok = True
            for name, tier, nonce in (("ssd_hit", "ssd", 1), ("ram_hit", "ram", 2)):
                times: list[float] = []
                box: dict = {}
                g.stream(
                    a.port,
                    f"{prefix}\n\nRequest {stamp + nonce}: write a long story about the sea.",
                    a.tokens,
                    times,
                    box,
                )
                box["decode_tps"] = decode_tps(
                    box.get("tokens") or 0,
                    times[0] if times else None,
                    times[-1] if times else None,
                )
                result[name] = {k: v for k, v in box.items() if k not in ("t0", "end")}
                ok = ok and hit_ok(box, tier) and box["decode_tps"] is not None
        result["complete"] = ok
        print(json.dumps(result), flush=True)
    finally:
        os.killpg(p.pid, signal.SIGKILL)
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1))
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
