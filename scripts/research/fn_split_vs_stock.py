"""Where does the Flash-Next split chain move the real checkpoint's arithmetic away from the stock path?

One real prompt (--tokens tokens of text), prefilled twice in one process on the served model: the stock configuration
(split mode off: every hook inert) and the split configuration (``Qwen4Hooks.install_split_prefill``, every span in its
prefill scope). Per decoder-layer sub-module the output rows are compared (relative L2 error, max abs) and the logits
give KL(stock || split) and top-1 agreement. Two controls calibrate what bf16 noise looks like on this model:
  stock-chunked  the stock path prefilled in two pieces against whole (the engine's own chunking noise),
  split-noraw    the split chain with the fixed-tile NAX projections swapped back to stock (which piece moves the logits).
Prints one line per module family per layer group and the logits summary; exit 0 (a measurement, not a gate).

usage: fn_split_vs_stock.py --model <checkpoint dir> [--tokens 1024] [--noraw]
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "python"), str(Path(__file__).resolve().parent)]

import fn_split_bisect as fsb  # noqa: E402

TEXT = (
    "The history of computing begins long before electronic machines. Charles Babbage designed the Analytical Engine in "
    "the 1830s, and Ada Lovelace wrote what is often called the first program for it. In the twentieth century, Alan "
    "Turing formalised computation, and the first electronic computers followed during and after the Second World War. "
    "Transistors replaced vacuum tubes, integrated circuits followed, and microprocessors put a computer on one chip. "
)


def prompt_ids(model: str, n: int, text_file: str | None = None) -> list[int]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    if text_file:
        return tok.encode(Path(text_file).read_text())[:n]
    ids = tok.encode(TEXT * (n // 40 + 2))
    return ids[:n]


def run(lm, ids, spans, split: bool):
    from yunshu_engine.arch.qwen4.flashnext import _span_scope
    from yunshu_engine.kernels import gdn_prefill

    gdn_prefill.configure_split(split, apc_aligned=False)
    log: list = []
    ctl: dict = {"record": None, "feed": None}
    fsb.instrument(lm, log, ctl)
    cache = lm.make_cache()
    mods: dict[str, list] = {}
    logits = []
    start = 0
    for end in spans:
        inputs = mx.array(ids[start:end], dtype=mx.int32)[None]
        with (
            _span_scope(end - start),
            contextlib.nullcontext() if split else gdn_prefill.step_kernel(),
        ):
            out = lm(inputs, cache=cache)
        logits.append(out.logits[0].astype(mx.float32))
        for name, o in log:
            mods.setdefault(name, []).append(
                (o[0] if isinstance(o, (tuple, list)) else o)[0].astype(mx.float32)
            )
        log.clear()
        mx.eval(logits[-1], *[m[-1] for m in mods.values()])
        start = end
    return {k: mx.concatenate(v, axis=0) for k, v in mods.items()}, mx.concatenate(
        logits, axis=0
    )


def rel(a, b) -> float:
    return (mx.linalg.norm(a - b) / (mx.linalg.norm(b) + 1e-9)).item()


def kld(ref, got) -> tuple[float, float]:
    lp = ref - mx.logsumexp(ref, axis=-1, keepdims=True)
    lq = got - mx.logsumexp(got, axis=-1, keepdims=True)
    k = (mx.exp(lp) * (lp - lq)).sum(axis=-1).mean().item()
    top1 = (
        (mx.argmax(ref, axis=-1) == mx.argmax(got, axis=-1))
        .astype(mx.float32)
        .mean()
        .item()
    )
    return k, top1


def report(tag, ref, got):
    (mr, lr), (mg, lg) = ref, got
    fams: dict[str, list[float]] = {}
    first = None
    for name in mr:
        e = rel(mg[name], mr[name])
        layer, fam = name.split(".", 1)
        fams.setdefault(fam, []).append(e)
        if first is None and e > 0.05:
            first = (name, e)
    k, t1 = kld(lr, lg)
    print(
        f"[{tag}] KL={k:.5f} top1={t1:.4f} first module with rel err > 5%: {first}",
        flush=True,
    )
    head = [f"{n}={rel(mg[n], mr[n]):.1e}" for n in list(mr)[:14]]
    print("  first modules:", " ".join(head), flush=True)
    for fam, es in fams.items():
        print(
            f"  {fam:24s} mean rel {sum(es) / len(es):.2e} max {max(es):.2e} (layers {len(es)})",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--noraw", action="store_true")
    ap.add_argument(
        "--text-file",
        help="real text (a kld corpus window) instead of the built-in passage",
    )
    a = ap.parse_args()
    lm = fsb.load_served(a.model)
    from yunshu_engine.arch.qwen4.hooks import Qwen4Hooks

    ids = prompt_ids(a.model, a.tokens, a.text_file)
    n = len(ids)
    half = (n // 2) // 64 * 64
    limit = (n - 1) // 64 * 64
    main_plan = [e for e in (2048, n) if e <= n]
    split_plan = sorted({e for e in (2048, limit, n) if 0 < e <= n})
    stock = run(lm, ids, [n], split=False)
    Qwen4Hooks().install_split_prefill(lm)
    split = run(lm, ids, [n], split=True)
    report("split whole vs stock whole", stock, split)
    stock2 = run(lm, ids, main_plan, split=False)
    report(f"stock plan {main_plan} vs stock whole", stock, stock2)
    split2 = run(lm, ids, split_plan, split=True)
    report(f"split plan {split_plan} vs stock whole", stock, split2)
    split3 = run(lm, ids, split_plan, split=True)
    report("split plan vs split plan (control)", split2, split3)
    if a.noraw:
        import mlx.nn as nn

        for layer in lm.model.layers:
            for _, m in layer.named_modules():
                if type(m).__name__ == "NaxRawLinear":
                    m.__class__ = nn.QuantizedLinear
        split4 = run(lm, ids, split_plan, split=True)
        report("split-noraw plan vs stock whole", stock, split4)


if __name__ == "__main__":
    main()
