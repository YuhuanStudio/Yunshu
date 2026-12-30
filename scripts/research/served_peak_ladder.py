"""Per-request peak memory of a served model against the admission estimate, in ONE process.

Runs INSIDE a gpuq job:  served_peak_ladder.py MODEL [--port 18995] [--rungs 8192 32768 65536] [--max-tokens 8] [--env K=V]
`yunshu serve` runs on the main thread; a client thread resets the MLX peak before each request (the served ledger's peak
only ever rises, which hid every rung after the load peak) and prints one JSON line per rung: prompt tokens, the engine's
logged estimate, peak growth over the active memory before the request, the freed-buffer cache and the footprint after.
"""

from __future__ import annotations

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)

import argparse
import json
import logging
import os
import re
import sys
import threading
import time
import urllib.request

GIB = 1 << 30
EST = re.compile(
    r"Memory admission: (\d+)-token prompt \(\+(\d+) max\) estimated ([0-9.]+) GiB"
)


def make_prompt(tokens: int, seed: int) -> str:
    """About ``tokens`` tokens of text that no earlier rung shares a prefix with (so no prefix-cache hit)."""
    return " ".join(
        f"Record {seed}-{i}: the sensor reported nominal values."
        for i in range(max(1, tokens // 14))
    )


def parse_estimate(message: str) -> float | None:
    m = EST.search(message)
    return float(m.group(3)) if m else None


def mask_kind(mask) -> str:
    if mask is None:
        return "none"
    if isinstance(mask, str):
        return mask
    shape = getattr(mask, "shape", None)
    if shape is None:
        return "array"
    rows, cols = (
        (int(x) for x in shape[-2:]) if len(shape) >= 2 else (1, int(shape[-1]))
    )
    return f"array/{mask.dtype}/{len(shape)}d/{rows // 512 * 512}x{cols // 8192 * 8}K"


def note_sdpa(stats: dict, q_len: int, kv: int, kind: str, transient: int) -> None:
    """Keep, per (query rows, kv bucket of 8192, mask kind), the call count and the largest transient bytes."""
    key = f"q{q_len}/kv{kv // 8192 * 8}K/{kind}"
    n, big = stats.get(key, (0, 0))
    stats[key] = (n + 1, max(big, transient))


def trace_sdpa(stats: dict) -> None:
    """Wrap the fast SDPA: every call with more than 8 query rows is evaluated alone and its peak growth over the
    active memory recorded (a probe only: the eval per call changes scheduling, not results)."""
    import mlx.core as mx

    orig = mx.fast.scaled_dot_product_attention

    def wrapped(q, k, v, *a, **kw):
        if q.shape[-2] <= 8:
            return orig(q, k, v, *a, **kw)
        mx.eval(q, k, v)
        before = mx.get_active_memory()
        mx.reset_peak_memory()
        out = orig(q, k, v, *a, **kw)
        mx.eval(out)
        note_sdpa(
            stats,
            q.shape[-2],
            k.shape[-2],
            mask_kind(kw.get("mask")),
            mx.get_peak_memory() - before,
        )
        return out

    mx.fast.scaled_dot_product_attention = wrapped


def eval_every_layers(k: int) -> None:
    """Probe of the eval-boundary fix: evaluate the output of every ``k``-th Qwen3.5 decoder layer of a prefill (more than
    8 rows) so a span's graph does not keep every layer's intermediates alive to the end of the span."""
    import mlx.core as mx
    from mlx_vlm.models.qwen3_5 import language as lang

    orig = lang.Qwen3_5DecoderLayer.__call__
    count = [0]

    def call(self, x, *a, **kw):
        out = orig(self, x, *a, **kw)
        if x.shape[1] > 8:
            count[0] += 1
            if count[0] % k == 0:
                mx.eval(out)
        return out

    lang.Qwen3_5DecoderLayer.__call__ = call


class Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.estimates: list[float] = []

    def emit(self, record: logging.LogRecord) -> None:
        est = parse_estimate(record.getMessage())
        if est is not None:
            self.estimates.append(est)


def client(
    a: argparse.Namespace, cap: Capture, rc: list[int], stats: dict | None = None
) -> None:
    import mlx.core as mx

    url = f"http://127.0.0.1:{a.port}"

    def get(path: str) -> dict:
        with urllib.request.urlopen(url + path, timeout=30) as r:
            return json.load(r)

    try:
        t0 = time.time()
        while True:
            if time.time() - t0 > 1500:
                raise RuntimeError("server not ready")
            try:
                mid = get("/v1/models")["data"][0]["id"]
                break
            except Exception:
                time.sleep(2)
        for i, rung in enumerate(a.rungs):
            mx.clear_cache()
            before = mx.get_active_memory()
            mx.reset_peak_memory()
            n0 = len(cap.estimates)
            body = {
                "model": mid,
                "messages": [
                    {"role": "user", "content": make_prompt(rung, i) + "\nSay ok."}
                ],
                "max_tokens": a.max_tokens,
                "temperature": 0,
                "enable_thinking": False,
            }
            req = urllib.request.Request(
                url + "/v1/chat/completions",
                json.dumps(body).encode(),
                {"Content-Type": "application/json"},
            )
            t_req = time.perf_counter()
            with urllib.request.urlopen(req, timeout=1800) as resp:
                usage = json.load(resp)["usage"]
            elapsed = time.perf_counter() - t_req
            peak = mx.get_peak_memory()
            est = cap.estimates[n0] if len(cap.estimates) > n0 else None
            if stats is not None:
                calls = {
                    k: [n, round(b / GIB, 3)] for k, (n, b) in sorted(stats.items())
                }
                print(json.dumps({"sdpa_rung": rung, "calls": calls}), flush=True)
                stats.clear()
            print(
                json.dumps(
                    {
                        "rung": rung,
                        "prompt_tokens": usage["prompt_tokens"],
                        "elapsed_s": round(elapsed, 2),
                        "estimate_gib": est,
                        "peak_growth_gib": round((peak - before) / GIB, 2),
                        "active_before_gib": round(before / GIB, 2),
                        "active_after_gib": round(mx.get_active_memory() / GIB, 2),
                        "cache_after_gib": round(mx.get_cache_memory() / GIB, 2),
                    }
                ),
                flush=True,
            )
    except BaseException as e:  # noqa: BLE001
        print(f"probe failed: {e!r}", file=sys.stderr, flush=True)
        rc[0] = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc[0])


def main(argv: list[str]) -> int:
    _hermetic.scrub(in_place=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--port", type=int, default=18995)
    ap.add_argument("--rungs", type=int, nargs="+", default=[8192, 32768, 65536])
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--trace-sdpa", action="store_true")
    ap.add_argument("--eval-layers", type=int, default=0)
    a = ap.parse_args(argv)
    for kv in a.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    cap = Capture()
    logging.getLogger().addHandler(cap)
    logging.getLogger().setLevel(logging.INFO)
    rc = [0]
    stats: dict | None = {} if a.trace_sdpa else None
    if stats is not None:
        trace_sdpa(stats)
    if a.eval_layers:
        eval_every_layers(a.eval_layers)
    threading.Thread(target=client, args=(a, cap, rc, stats), daemon=True).start()
    from yunshu_cli import main as cli

    sys.argv = ["yunshu", "serve", "-m", a.model, "--port", str(a.port)]
    cli()
    return 1  # serve returned without the client finishing


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
