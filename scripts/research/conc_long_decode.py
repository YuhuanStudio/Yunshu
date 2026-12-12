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
import threading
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
        "times": [c[0] for c in chunks],
    }


def gap_stats(
    times: list[float], lo: float | None = None, hi: float | None = None
) -> dict:
    """Decode gaps of one stream's token arrival ``times`` inside the window [lo, hi] (None: unbounded): token count, tok/s
    over the window's own first-to-last token, and the max / p50 / p95 gap between consecutive tokens."""
    t = [x for x in times if (lo is None or x >= lo) and (hi is None or x <= hi)]
    if len(t) < 2:
        return {"tokens": len(t)}
    gaps = sorted(b - a for a, b in zip(t, t[1:], strict=False))

    def q(f: float) -> float:
        return gaps[min(len(gaps) - 1, int(f * len(gaps)))]

    # a spec-decode step delivers several tokens at once (zero gaps), so the p50 is ~0: ``stalls`` (gaps > 100 ms) and their
    # total time say how long the row was frozen
    stalls = [g for g in gaps if g > 0.1]
    return {
        "tokens": len(t),
        "tok_s": round((len(t) - 1) / (t[-1] - t[0]), 2) if t[-1] > t[0] else None,
        "stalls": len(stalls),
        "stalled_s": round(sum(stalls), 2),
        "gap_max_s": round(gaps[-1], 3),
        "gap_p50_s": round(q(0.5), 3),
        "gap_p95_s": round(q(0.95), 3),
    }


def contended_gaps(streams: list[dict], side: bool) -> list[dict]:
    """Per stream, the decode gap stats in the window other prompts prefill vs after. ``side``: stream 0 is the running row and
    stream 1 the arriving prompt (before = first token to the side's submit, during = side submit to side's first token, after =
    from there). Otherwise ``during`` is this stream's first token to the latest first token of the others, ``after`` the rest."""
    out = []
    for i, s in enumerate(streams):
        t = s.get("times") or []
        if not t:
            out.append({})
            continue
        if side:
            if i == 1:
                out.append({"all": gap_stats(t)})
                continue
            o = streams[1]
            lo, hi = o.get("t_start"), o.get("first")
            if lo is None or hi is None:
                out.append({"all": gap_stats(t)})
                continue
            out.append(
                {
                    "before": gap_stats(t, None, lo),
                    "during": gap_stats(t, lo, hi),
                    "after": gap_stats(t, hi, None),
                }
            )
            continue
        others = [
            o["first"] for j, o in enumerate(streams) if j != i and o.get("first")
        ]
        hi = max(others) if others else None
        if hi is None or hi <= s["first"]:
            out.append({"all": gap_stats(t)})
        else:
            out.append(
                {"during": gap_stats(t, None, hi), "after": gap_stats(t, hi, None)}
            )
    return out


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


def one(
    port: int,
    prompt: str,
    max_tokens: int,
    timeout: float,
    wait_for: threading.Event | None = None,
    delay: float = 0.0,
    on_first: threading.Event | None = None,
    want_logprobs: bool = False,
) -> dict:
    """One streamed request. ``wait_for``: start ``delay`` s after that event (a staggered arrival); ``on_first``: set at
    this stream's first token; ``t_start`` (perf_counter at submit) is returned so a window can be cut around it."""
    if wait_for is not None:
        wait_for.wait()
        time.sleep(delay)
    extra = {"logprobs": True, "top_logprobs": 0} if want_logprobs else {}
    body = json.dumps(
        {
            **extra,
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
    lps: list = []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                j = json.loads(line[5:])
                if j.get("usage"):
                    usage = int(j["usage"].get("completion_tokens") or 0)
                choice = (j.get("choices") or [{}])[0]
                for e in (choice.get("logprobs") or {}).get("content") or []:
                    lps.append((e.get("token"), e.get("logprob")))
                delta = choice.get("delta") or {}
                if (
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("reasoning")
                ):
                    chunks.append((time.perf_counter(), 1))
                    if on_first is not None and len(chunks) == 1:
                        on_first.set()
    except urllib.error.HTTPError as e:
        return {"status": e.code, "error": e.read().decode("utf-8", "replace")[:200]}
    except Exception as e:  # noqa: BLE001
        return {"status": None, "error": repr(e)[:200]}
    out = {"status": 200, "t_start": t0, **stream_stats(t0, chunks, usage)}
    if want_logprobs:
        out["logprobs"] = (
            lps  # the arithmetic check: A/B runs compare these token by token
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--port", type=int, default=18993)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument(
        "--side-ctx",
        type=int,
        default=0,
        help="a side request of this many tokens arrives --side-delay s after stream 0's first token (stream 0 uses --ctx, "
        "--n is ignored); stream 0's decode is cut into before / during / after the side prefill",
    )
    ap.add_argument("--side-delay", type=float, default=2.0)
    ap.add_argument("--side-max-tokens", type=int, default=8)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import apc_restart_probe as probe
    import prompt_len

    os.environ.update(YUNSHU_DEBUG_ROUTES="1", YUNSHU_AUTH_DISABLED="1")
    tok = prompt_len.load_tokenizer(a.model)
    ctxs = [a.ctx, a.side_ctx] if a.side_ctx else [a.ctx] * a.n
    maxes = [a.max_tokens, a.side_max_tokens] if a.side_ctx else [a.max_tokens] * a.n
    # distinct prompts of the asked length: the leading "conversation i" keeps every prefix chunk apart (a reversed text, as an
    # earlier version used, tokenizes to ~1.8x the tokens: a "256K" side prompt was 466K)
    prompts = [
        f"conversation {i} " + probe.make_prompt(tok, ctx - 8)
        for i, ctx in enumerate(ctxs)
    ]
    a.n = len(prompts)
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
            first0 = threading.Event()
            futs = [
                ex.submit(
                    one,
                    a.port,
                    t,
                    maxes[i],
                    3000,
                    first0 if (a.side_ctx and i == 1) else None,
                    a.side_delay,
                    first0 if (a.side_ctx and i == 0) else None,
                    bool(a.side_ctx and i == 1) or a.n == 1,
                )
                for i, t in enumerate(prompts)
            ]
            res = [f.result() for f in futs]
        result["gaps"] = contended_gaps(res, side=bool(a.side_ctx))
        mem = json.load(
            urllib.request.urlopen(
                f"http://127.0.0.1:{a.port}/v1/yunshu/memory", timeout=30
            )
        )
        result["metal_peak_gib"] = round(
            ((mem.get("mlx") or {}).get("peak_bytes") or 0) / GIB, 2
        )
        result["streams"] = [
            {k: v for k, v in s.items() if k not in ("first", "last", "times")}
            for s in res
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
            for s, want in zip(res, maxes, strict=True)
            if s.get("status") == 200 and (s.get("tokens") or 0) < want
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
