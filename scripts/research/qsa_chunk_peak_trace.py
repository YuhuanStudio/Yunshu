"""Which buffer of one long prefill chunk grows with the context? Per-op Metal peak of the QSA attention path (one process, via gpuq).

    qsa_chunk_peak_trace.py --model DIR --out F.json [--ctx 262144] [--chunk 2048]

The engine loads, the first ``ctx - chunk`` tokens prefill through the model's own forward, then the last chunk runs with the pieces of one full-attention layer wrapped
(``select_from_projected``, ``_prepare_projected_qkv``, ``dispatch_qsa_attention``, ``_create_qwen3_5_attention_mask``, the forward's ``_qsa_attention`` and ``_gated_delta``):
each call evaluates its result, and its Metal peak above the memory active when it started is recorded (bytes per context token = that / ctx). Fails closed when no wrapped piece ran.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import traceback
from pathlib import Path

GIB = 1 << 30


def summarize(rows: list[dict], ctx: int) -> list[dict]:
    """Per piece: calls, the largest peak-over-start, and that in bytes per context token."""
    out: dict[str, dict] = {}
    for r in rows:
        e = out.setdefault(
            r["name"], {"name": r["name"], "calls": 0, "max_peak_gib": 0.0}
        )
        e["calls"] += 1
        e["max_peak_gib"] = max(e["max_peak_gib"], r["peak_over_start"] / GIB)
    for e in out.values():
        e["bytes_per_context_token"] = round(e["max_peak_gib"] * GIB / ctx, 1)
        e["max_peak_gib"] = round(e["max_peak_gib"], 3)
    return sorted(out.values(), key=lambda e: -e["max_peak_gib"])


def leaves(x):
    import mlx.core as mx

    if isinstance(x, mx.array):
        return [x]
    if isinstance(x, (list, tuple)):
        return [a for y in x for a in leaves(y)]
    if hasattr(x, "__dict__"):
        return [a for y in vars(x).values() for a in leaves(y)]
    return []


async def run(a) -> dict:
    import mlx.core as mx
    from mlx_vlm.models.qwen4_exp import language as ql

    from yunshu_engine import settings
    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig

    settings.set_override("YUNSHU_APC_MEMORY_GB", 1.0)
    engine = Engine(str(a.model), EngineConfig(prefill_step_size=512))
    await engine.start()
    lm = engine._model.language_model
    passage = "The lighthouse stood at the edge of the cliff and the keeper wrote the weather in a worn ledger. "
    base = engine._tokenizer.encode(passage)
    ids = (base * (a.ctx // len(base) + 1))[: a.ctx]
    cache = lm.make_cache()
    for i in range(0, a.ctx - a.chunk, a.chunk):
        out = lm(mx.array([ids[i : i + a.chunk]]), cache=cache)
        mx.eval(out.logits)
        mx.eval([c.state for c in cache if hasattr(c, "state")])
    rows: list[dict] = []
    armed = [False]

    def wrap(owner, attr, name):
        inner = getattr(owner, attr)

        def timed(*args, **kw):
            if not armed[0]:
                return inner(*args, **kw)
            mx.eval(mx.zeros(1))
            base_active = mx.get_active_memory()
            mx.reset_peak_memory()
            res = inner(*args, **kw)
            mx.eval(*leaves(res))
            rows.append(
                {"name": name, "peak_over_start": mx.get_peak_memory() - base_active}
            )
            return res

        setattr(owner, attr, timed)

    fwd = ql.Qwen4ExpBatchInvariantForward
    wrap(
        ql.Qwen4ExpQSAIndexer, "select_from_projected", "indexer.select_from_projected"
    )
    wrap(
        ql.Qwen4ExpAttention,
        "_prepare_projected_qkv",
        "attention._prepare_projected_qkv",
    ) if hasattr(ql, "Qwen4ExpAttention") else None
    wrap(ql, "dispatch_qsa_attention", "dispatch_qsa_attention")
    wrap(ql, "_create_qwen3_5_attention_mask", "attention_mask")
    wrap(fwd, "_qsa_attention", "forward._qsa_attention (whole)")
    wrap(fwd, "_gated_delta", "forward._gated_delta (whole)")
    armed[0] = True
    mx.reset_peak_memory()
    out = lm(mx.array([ids[a.ctx - a.chunk : a.ctx]]), cache=cache)
    mx.eval(out.logits)
    armed[0] = False
    if not rows:
        raise RuntimeError("no wrapped piece ran in the last chunk")
    res = {
        "kind": "qsa_chunk_peak_trace",
        "ctx": a.ctx,
        "chunk": a.chunk,
        "pieces": summarize(rows, a.ctx),
        "complete": True,
    }
    await engine.stop()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--chunk", type=int, default=2048)
    a = ap.parse_args()
    try:
        res = asyncio.run(run(a))
    except BaseException as e:  # noqa: BLE001
        traceback.print_exc()
        res = {
            "kind": "qsa_chunk_peak_trace",
            "complete": False,
            "error": f"{type(e).__name__}: {str(e)[:300]}",
        }
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)
    return 0 if res.get("complete") else 1


if __name__ == "__main__":
    sys.exit(main())
