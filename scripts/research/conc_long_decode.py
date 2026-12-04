"""N concurrent long prompts, each streamed: per-stream TTFT and decode tok/s, the aggregate, and the Metal peak (run under gpuq).

    conc_long_decode.py --model DIR --work DIR --ctx 131072 --n 4 [--max-tokens 128] [--out F.json]

Every stream carries its own long prompt (distinct text) and asks for exactly --max-tokens tokens (min_tokens = max_tokens), so the decode phases overlap
once the prefills are done. A stream's decode rate is (tokens - 1) / (last chunk - first chunk); the aggregate is all tokens over the span from the
first stream's first token to the last stream's last token. A stream that ends in the engine's own memory refusal is recorded, not a failure; a dropped
connection, a 5xx or a stream that ends early fails the run (exit 1). Server and prompts as concurrent_admission.py.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import signal
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

GIB = 1 << 30


def stream_stats(t_start: float, chunks: list[tuple[float, int]], tokens: int) -> dict:
    """TTFT and decode rate of one stream: ``chunks`` = (arrival time, tokens carried), ``tokens`` = the completion count."""
    if not chunks:
        return {"ttft_s": None, "decode_tok_s": None, "tokens": tokens}
    first, last = chunks[0][0], chunks[-1][0]
    rate = (tokens - 1) / (last - first) if tokens > 1 and last > first else None
    return {
        "ttft_s": round(first - t_start, 3),
        "decode_tok_s": round(rate, 2) if rate else None,
        "tokens": tokens,
        "first": first,
        "last": last,
    }


def aggregate(streams: list[dict]) -> dict:
    """Aggregate decode tok/s over the span first-token to last-token across the streams that produced tokens."""
    done = [s for s in streams if s.get("first") is not None and s.get("tokens")]
    if not done:
        return {"aggregate_tok_s": None}
    span = max(s["last"] for s in done) - min(s["first"] for s in done)
    total = sum(s["tokens"] for s in done)
    # the span where every stream decodes at once, when there is one
    both_start = max(s["first"] for s in done)
    both_end = min(s["last"] for s in done)
    out = {"aggregate_tok_s": round(total / span, 2) if span > 0 else None}
    if both_end > both_start:
        out["overlap_s"] = round(both_end - both_start, 2)
    return out


def one(port: int, prompt: str, max_tokens: int, timeout: float) -> dict:
    body = json.dumps(
        {
            "model": "m",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "min_tokens": max_tokens,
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
    chunks: list[tuple[float, int]] = []
    usage = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                j = json.loads(line[5:])
                if j.get("usage"):
                    usage = int(j["usage"].get("completion_tokens") or 0)
                delta = (j.get("choices") or [{}])[0].get("delta") or {}
                if (
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("reasoning")
                ):
                    chunks.append((time.perf_counter(), 1))
    except urllib.error.HTTPError as e:
        return {"status": e.code, "error": e.read().decode("utf-8", "replace")[:200]}
    except Exception as e:  # noqa: BLE001
        return {"status": None, "error": repr(e)[:200]}
    return {"status": 200, **stream_stats(t0, chunks, usage)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--port", type=int, default=18993)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import apc_restart_probe as probe
    import prompt_len

    os.environ.update(YUNSHU_DEBUG_ROUTES="1", YUNSHU_AUTH_DISABLED="1")
    tok = prompt_len.load_tokenizer(a.model)
    prompts = [
        f"conversation {i} "
        + (
            probe.make_prompt(tok, a.ctx - 8)[::-1]
            if i % 2
            else probe.make_prompt(tok, a.ctx - 8)
        )
        for i in range(a.n)
    ]
    home = os.path.join(a.work, "home")
    os.makedirs(home, exist_ok=True)
    p = probe.serve(a.model, a.port, home, os.path.join(a.work, "s.log"))
    result: dict = {
        "ctx": a.ctx,
        "n": a.n,
        "max_tokens": a.max_tokens,
        "complete": False,
    }
    try:
        with (
            probe.heartbeat("concurrent long streams"),
            cf.ThreadPoolExecutor(a.n) as ex,
        ):
            res = list(ex.map(lambda t: one(a.port, t, a.max_tokens, 3000), prompts))
        mem = json.load(
            urllib.request.urlopen(
                f"http://127.0.0.1:{a.port}/v1/yunshu/memory", timeout=30
            )
        )
        result["metal_peak_gib"] = round(
            ((mem.get("mlx") or {}).get("peak_bytes") or 0) / GIB, 2
        )
        result["streams"] = [
            {k: v for k, v in s.items() if k not in ("first", "last")} for s in res
        ]
        result.update(aggregate(res))
        bad = [
            s
            for s in res
            if s.get("status") != 200
            and not (
                s.get("status")
                and 400 <= s["status"] < 500
                and "memory" in str(s.get("error", "")).lower()
            )
        ]
        short = [
            s
            for s in res
            if s.get("status") == 200 and (s.get("tokens") or 0) < a.max_tokens
        ]
        result["failures"] = bad + short
        result["complete"] = not (bad or short)
        print(json.dumps(result), flush=True)
    finally:
        os.killpg(p.pid, signal.SIGKILL)
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1))
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
