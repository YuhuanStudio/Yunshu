"""Host vs GPU split of a short cold Qwen4 prefill inside the real engine process (GPU; submit through gpuq).

    python ttft1k_probe.py --model DIR --out OUT.json [--tokens 1096] [--lens 1088,8 | 1096] [--reps 6]

Per rep: ``build`` = host time for the model call to return its lazy graph, ``wait`` = time to finish after ``mx.eval``
(GPU time not hidden by the host), ``total``. build ~ total means host-bound. Also counts calls of the fused HC prefill,
the sparse QSA prefill and the chunked GDN kernel so a kernel set that does not engage shows. Exits nonzero if a rep fails.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path


def summarize_reps(reps: list[dict[str, float]]) -> dict[str, float]:
    """Median of each key over the reps (first rep dropped as warm-up when more than two)."""
    use = reps[1:] if len(reps) > 2 else reps
    if not use:
        raise ValueError("no reps")
    return {k: round(statistics.median(r[k] for r in use), 2) for k in use[0]}


OFF_PARTS = ("gdn", "proj", "attn")


def parse_off(text: str) -> list[str]:
    """``--off gdn,proj`` -> validated part names (the split-invariant pieces to switch to their stock arithmetic)."""
    parts = [p for p in text.split(",") if p]
    bad = [p for p in parts if p not in OFF_PARTS]
    if bad:
        raise ValueError(f"unknown part {bad}; choose from {OFF_PARTS}")
    return parts


def apply_off(parts: list[str]) -> None:
    """gdn: stock GatedDeltaNet call; proj: the split projection path off (stock projections);
    attn: stock-arithmetic prefill attention. The scope stays on for everything not named."""
    from yunshu_engine.blocks import gdn_split
    from yunshu_engine.kernels import gdn_prefill

    if "gdn" in parts:
        gdn_split.conv_eligible = lambda *a, **k: False
    if "proj" in parts:
        gdn_prefill.split_projection = lambda: False
    if "attn" in parts:
        gdn_prefill.split_math = lambda: False


async def run(args) -> dict:
    import mlx.core as mx

    from yunshu_engine import settings
    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig
    from yunshu_verify.refequiv import worker

    sys.path.insert(0, str(Path(__file__).parent))
    from prefill_split import _arrays, tokens_for

    if args.depth:
        from yunshu_engine.kernels import prefill_window

        prefill_window.DEPTH = args.depth
    settings.set_override("YUNSHU_DRAFT", "off")
    settings.set_override("YUNSHU_APC_MEMORY_GB", 1.0)
    settings.set_override("YUNSHU_APC_DISK", False)
    engine = Engine(str(args.model), EngineConfig(prefill_step_size=2048))
    await engine.start()
    tok = worker.tokenizer_of(engine)
    words = Path("/usr/share/dict/words").read_text().split()
    lm = engine._model.language_model
    counts: dict[str, int] = {}

    def count(owner, attr, name):
        orig = getattr(owner, attr)

        def f(*a, **k):
            counts[name] = counts.get(name, 0) + 1
            return orig(*a, **k)

        setattr(owner, attr, f)

    from yunshu_engine.arch.qwen4.kernels import hc_prefill

    count(hc_prefill, "forward", "hc_prefill_forward")
    count(mx.fast, "gated_delta_update", "gdn_chunked_fast")
    try:
        from yunshu_engine.arch.qwen4.kernels import qsa_sparse_prefill as q

        for n in dir(q):
            if n.startswith(("sparse", "prefill")) and callable(getattr(q, n)):
                count(q, n, "qsa_" + n)
    except Exception as e:  # noqa: BLE001
        counts["qsa_probe_error"] = repr(e)

    apply_off(parse_off(args.off))
    text = tokens_for(tok, words, args.tokens, 7)
    ids = tok.encode(text)[: args.tokens]
    lens = [int(x) for x in args.lens.split(",")] if args.lens else [len(ids)]
    if sum(lens) != len(ids):
        ids = ids[: sum(lens)]
    out: dict = {"prompt_tokens": len(ids), "lens": lens, "settings": {}}
    reps = []
    for r in range(args.reps):
        counts.clear()
        cache = lm.make_cache()
        mx.synchronize()
        t0 = time.perf_counter()
        pos = 0
        build = 0.0
        for n in lens:
            chunk = mx.array(ids[pos : pos + n], dtype=mx.int32)[None]
            pos += n
            tb = time.perf_counter()
            if args.scope:
                from yunshu_engine.kernels import gdn_prefill

                with gdn_prefill.span_scope(n, True):
                    res = lm(chunk, cache=cache, logits_to_keep=1)
            else:
                res = lm(chunk, cache=cache, logits_to_keep=1)
            lg = res.logits if hasattr(res, "logits") else res
            build += time.perf_counter() - tb
            mx.eval(lg[:, -1], _arrays([c.state for c in cache]))
        total = time.perf_counter() - t0
        reps.append(
            {
                "total_ms": total * 1e3,
                "build_ms": build * 1e3,
                "wait_ms": (total - build) * 1e3,
            }
        )
        out["counts_last"] = dict(counts)
        print(r, reps[-1], dict(counts), flush=True)
    out["summary"] = summarize_reps(reps)
    out["reps"] = reps
    if not out["counts_last"].get("hc_prefill_forward"):
        out["failed"] = "fused HC prefill never engaged"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tokens", type=int, default=1096)
    ap.add_argument("--lens", default="")
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument(
        "--scope",
        action="store_true",
        help="run spans in the split-invariant scope like the driver",
    )
    ap.add_argument(
        "--off", default="", help="with --scope: gdn,proj,attn to run stock"
    )
    ap.add_argument(
        "--depth", type=int, default=0, help="prefill window depth (0: keep)"
    )
    args = ap.parse_args()
    res = asyncio.run(run(args))
    args.out.write_text(json.dumps(res))
    print(json.dumps(res["summary"]))
    if res.get("failed"):
        print("FAIL", res["failed"])
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
