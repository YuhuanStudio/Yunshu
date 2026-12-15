"""SPEC-8 Part B: per-category GPU time per delta span at depth — where 700-850 us/token goes.

One depth per job. The engine cold-prefills the calibrated depth once and stores the
checkpoint; every delta span then runs as a follow-up turn that RESTORES the prefix (the
production agent path, rsi/READY-S4's probe pattern), twice per span size:

- a BRACKETED turn: every category call is wrapped with the decode harness's sync pattern
  (eval inputs + synchronize BEFORE the timed window, eval outputs after), so each bracket's
  ms is the category's own GPU+launch time and the backlog flush lands outside the window;
- an unbracketed turn: the turn wall plus the driver's fn_span log (submit = host graph
  build, wait = the step's eval wait — the production per-span metric).

Categories and call sites — the PREFILL spans run the model's PLAIN forward (the first
category run, jobs 1212-000956/8/1000, patched the batch-invariant singleton and captured
only zen_select+attend: the singleton's _qsa_attention never fires on prefill), so the
brackets go on the plain-path classes:
  model_forward  Qwen4ExpModel.__call__            the whole span forward (1 call/span)
  layer          Qwen4ExpDecoderLayer.__call__     every layer (40 calls/span)
  qsa_total      Qwen4ExpAttention.__call__        the whole QSA layer (10 calls/span)
  indexer_total  Qwen4ExpQSAIndexer.select_from_projected   the whole indexer (10 calls/span)
  indexer_kernel qsa_zen_select.zen_select         the score+select kernel (nested)
  qsa_attn       qsa_sparse_prefill.attend         the tensor-unit sparse attention kernel (nested)
  gdn            Qwen4ExpGatedDeltaNet.__call__    the whole GDN layer incl. its projections (30/span)
  moe            Qwen4ExpSparseMoeBlock.__call__   the MoE block (40/span)
  hc             Qwen4ExpGatedResidual.__call__    the hyper-connection
  norm / norm_gated / ple   Qwen4ExpRMSNorm(Gated).__call__, Qwen4ExpPLELayer.__call__
  qsa_proj       derived = qsa_total - indexer_total - qsa_attn (QSA projections/gate/o_proj + the indexer's non-kernel parts)
  span_submit / span_wait  the driver's fn_span log (unbracketed turn): host graph-build vs eval wait
  ple_wait       the driver's fn_ple log: the PLE-row SSD read wait per span (the submit-window suspect)

Per category: us/token = bracketed-turn ms total / span tokens. Bracketed turns are
serialized (no pipelining) — their wall is not a cost claim; the unbracketed turn is.

    python scripts/research/row9_category_probe.py --model DIR --depth 131072 \
        --spans 512,2048 --apc-dir <build-root>/tmp/s8-cat-128k \
        --out results/row9-cat-128k.json

Probes only; no engine change. GPU only through gpuq (--quiet, declared mem-gb).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

SYSTEM = "You are a helpful assistant."
FN_SPAN = re.compile(
    r"fn_span path=driver ids=(\d+) span=(\d+):(\d+) len=(\d+) cut=(\S+) "
    r"submit=([\d.]+) wait=([\d.]+) ms \(step of (\d+) span"
)
FN_PLE = re.compile(
    r"fn_ple span=(\d+):(\d+) ple_wait=([\d.]+) ms rows=(\d+) prefetched=(\d+) "
    r"\(before: ([\d.]+) ms (\d+) rows; row cache (\d+)/(\d+) hits, ([\d.]+) MB\)"
)


def log(msg: str) -> None:
    print(f"[cat {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Cats:
    def __init__(self) -> None:
        self.ms: dict[str, float] = {}
        self.calls: dict[str, int] = {}

    def add(self, name: str, dt: float) -> None:
        self.ms[name] = self.ms.get(name, 0.0) + dt * 1e3
        self.calls[name] = self.calls.get(name, 0) + 1


class SpanLog(logging.Handler):
    """Captures the driver's fn_span + fn_ple INFO lines (per-span host/GPU and PLE-read costs)."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.records: list[dict] = []
        self.ple: list[dict] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        try:
            m = FN_SPAN.search(msg)
        except Exception:
            m = None
        if m:
            self.records.append(
                {
                    "ids": int(m.group(1)),
                    "start": int(m.group(2)),
                    "end": int(m.group(3)),
                    "len": int(m.group(4)),
                    "cut": m.group(5),
                    "submit_ms": float(m.group(6)),
                    "wait_ms": float(m.group(7)),
                    "spans_in_step": int(m.group(8)),
                }
            )
            return
        try:
            p = FN_PLE.search(msg)
        except Exception:
            p = None
        if p:
            self.ple.append(
                {
                    "start": int(p.group(1)),
                    "end": int(p.group(2)),
                    "ple_wait_ms": float(p.group(3)),
                    "rows": int(p.group(4)),
                    "prefetched": int(p.group(5)),
                    "before_ms": float(p.group(6)),
                    "before_rows": int(p.group(7)),
                    "cache_hits": f"{p.group(8)}/{p.group(9)}",
                    "cache_mb": float(p.group(10)),
                }
            )


async def main(args) -> int:
    if args.src:
        sys.path.insert(0, str(Path(args.src) / "python"))

    import mlx.core as mx
    from mlx.utils import tree_flatten

    from yunshu_engine import settings

    settings.set_override("YUNSHU_DRAFT", "off")
    if args.apc_dir:
        settings.set_override("YUNSHU_APC_DISK_DIR", str(args.apc_dir))

    import prompt_len
    from memory_ab import code_doc
    from row9_kv_copy_probe import build_delta, msgs_tokens

    tok = prompt_len.load_tokenizer(args.model)
    text = prompt_len.build_text(
        tok,
        code_doc(args.seed, args.depth * 2),
        args.depth,
        suffix="\nName one function.",
        system=SYSTEM,
    )
    messages1 = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": text},
    ]
    depth_served = msgs_tokens(tok, messages1)
    log(f"depth target {args.depth}, served {depth_served}")
    if abs(depth_served - args.depth) > 8:
        log("FATAL: depth calibration off")
        return 2

    import yunshu_engine
    from yunshu_engine.arch.qwen4 import flashnext as fn
    from yunshu_engine.arch.qwen4.family import qwen4_first_module
    from yunshu_engine.arch.qwen4.kernels import qsa_sparse_prefill, qsa_zen_select
    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig

    log(f"yunshu_engine from: {yunshu_engine.__file__}")

    ql = qwen4_first_module("language")

    if args.dry_run:
        # CPU-only: every bracket target must resolve before a window is spent on it.
        # The PREFILL spans run the model's PLAIN forward (evidence: rsi jobs 1212-000956/8/1000
        # captured zen_select+attend but NOT the batch-invariant singleton's _qsa_attention),
        # so the brackets go on the plain-path classes.
        from yunshu_engine.arch.qwen4.kernels import qwen4_gdn as qwen4_gdn_chk
        from yunshu_engine.blocks import gdn_window as gdn_window_chk

        import mlx_vlm.models.qwen3_5.language as q35_chk

        targets = {
            "Qwen4ExpModel.__call__": getattr(ql.Qwen4ExpModel, "__call__", None),
            "Qwen4ExpDecoderLayer.__call__": getattr(
                ql.Qwen4ExpDecoderLayer, "__call__", None
            ),
            "Qwen4ExpAttention.__call__": getattr(
                ql.Qwen4ExpAttention, "__call__", None
            ),
            "Qwen4ExpGatedDeltaNet.__call__": getattr(
                ql.Qwen4ExpGatedDeltaNet, "__call__", None
            ),
            "Qwen4ExpSparseMoeBlock.__call__": getattr(
                ql.Qwen4ExpSparseMoeBlock, "__call__", None
            ),
            "Qwen4ExpGatedResidual.__call__": getattr(
                ql.Qwen4ExpGatedResidual, "__call__", None
            ),
            "Qwen4ExpRMSNorm.__call__": getattr(ql.Qwen4ExpRMSNorm, "__call__", None),
            "Qwen4ExpRMSNormGated.__call__": getattr(
                ql.Qwen4ExpRMSNormGated, "__call__", None
            ),
            "Qwen4ExpPLELayer.__call__": getattr(ql.Qwen4ExpPLELayer, "__call__", None),
            "Qwen4ExpQSAIndexer.select_from_projected": getattr(
                ql.Qwen4ExpQSAIndexer, "select_from_projected", None
            ),
            "qsa_zen_select.zen_select": getattr(qsa_zen_select, "zen_select", None),
            "qsa_sparse_prefill.attend": getattr(qsa_sparse_prefill, "attend", None),
            "fwd._gated_delta": getattr(
                ql._QWEN4_BATCH_INVARIANT_FORWARD, "_gated_delta", None
            ),
            "fn.qsa_rows": getattr(fn, "qsa_rows", None),
            "GDNWindowRecurrence.__call__": getattr(
                gdn_window_chk, "GDNWindowRecurrence", None
            ),
            "qwen4_gdn.gated_delta": getattr(qwen4_gdn_chk, "gated_delta", None),
            "q35_lang.gated_delta_update": getattr(q35_chk, "gated_delta_update", None),
        }
        missing = [k for k, v in targets.items() if v is None]
        hist = messages1 + [{"role": "assistant", "content": "ok"}]
        deltas = {}
        for size in args.span_sizes:
            _, added = build_delta(tok, hist, size, args.seed + size)
            deltas[str(size)] = added
        Path(args.out).write_text(
            json.dumps(
                {
                    "dry_run": True,
                    "depth_target": args.depth,
                    "depth_served": depth_served,
                    "deltas": deltas,
                    "missing_targets": missing,
                    "engine": yunshu_engine.__file__,
                },
                indent=1,
            )
        )
        log(
            f"dry-run: missing targets {missing or 'none'}; deltas {deltas}; wrote {args.out}"
        )
        return 1 if missing else 0

    # ---- brackets (the decode harness's sync pattern: backlog flush lands outside the window) ----
    state = {"on": False}
    cats = Cats()

    def arrays(x):
        return [a for _, a in tree_flatten(x) if isinstance(a, mx.array)]

    def wrap(f, name):
        def inner(*a, **k):
            if not state["on"]:
                return f(*a, **k)
            mx.eval(arrays((a, k)))
            mx.synchronize()
            t = time.perf_counter()
            r = f(*a, **k)
            mx.eval(arrays(r))
            mx.synchronize()
            cats.add(name, time.perf_counter() - t)
            return r

        return inner

    patches: list[tuple] = []

    def patch(obj, name, cat):
        orig = getattr(obj, name)
        setattr(obj, name, wrap(orig, cat))
        patches.append((obj, name, orig))

    # ---- fn_span capture (the driver's per-span host/GPU split) ----
    spanlog = SpanLog()
    drv = logging.getLogger("yunshu_engine.round_driver.driver")
    drv.addHandler(spanlog)
    drv.setLevel(logging.INFO)

    engine = Engine(args.model, EngineConfig())
    await engine.start()
    log("engine started")

    # The brackets go on AFTER engine load: the loader's vendor-check inspects the signature of
    # QSAIndexer.select_from_projected (a class method) and rejects a wrapper's (*a, **k)
    # signature — job 1212-010301 died in engine start on exactly that. Instance/class patches
    # applied post-load are still seen by every call (method lookup goes through the class).
    #
    # The prefill spans run the model's PLAIN forward (the batch-invariant singleton's
    # _qsa_attention/_gated_delta never fire on it — jobs 1212-000956/8/1000 captured
    # zen_select+attend but not those), so the category brackets go on the plain-path
    # classes; nesting: model_forward > layer > (qsa_total > indexer_total > indexer_kernel,
    # qsa_attn) / gdn / moe / hc / norm / ple.
    patch(ql.Qwen4ExpModel, "__call__", "model_forward")
    patch(ql.Qwen4ExpDecoderLayer, "__call__", "layer")
    patch(ql.Qwen4ExpAttention, "__call__", "qsa_total")
    patch(ql.Qwen4ExpGatedDeltaNet, "__call__", "gdn")
    patch(ql.Qwen4ExpSparseMoeBlock, "__call__", "moe")
    patch(ql.Qwen4ExpGatedResidual, "__call__", "hc")
    patch(ql.Qwen4ExpRMSNorm, "__call__", "norm")
    patch(ql.Qwen4ExpRMSNormGated, "__call__", "norm_gated")
    patch(ql.Qwen4ExpPLELayer, "__call__", "ple")
    patch(ql.Qwen4ExpQSAIndexer, "select_from_projected", "indexer_total")
    patch(qsa_zen_select, "zen_select", "indexer_kernel")
    patch(qsa_sparse_prefill, "attend", "qsa_attn")
    # The fused-chain prefill path (flashnext.fused_chain_forward) dispatches GDN through the
    # singleton's batched row call (multi-span steps: _gated_delta_rows; single span:
    # _gated_delta) and QSA through qsa_rows — the v2 run (jobs 1212-0115xx) captured neither
    # (gdn=0): bracket them too, or GDN stays a residual.
    fwd = ql._QWEN4_BATCH_INVARIANT_FORWARD
    if hasattr(
        fwd, "_gated_delta_rows"
    ):  # oMLX fused GDN installs it; absent here -> the
        patch(
            fwd, "_gated_delta_rows", "gdn_rows"
        )  # single-span _gated_delta loop is the path
    patch(fwd, "_gated_delta", "gdn_single")
    patch(fn, "qsa_rows", "qsa_rows")
    # v3 still measured gdn=0 while norm_gated fired 60x (30 GDN layers x 2): the prefill GDN
    # body runs WITHOUT entering Qwen4ExpGatedDeltaNet.__call__ — the candidates code reading
    # leaves are the window recurrence, the qwen4_gdn kernel entry, and the qwen3_5 recurrence
    # wrapper (its __call__ calls gated_delta_update as a module global). Bracket all three;
    # whichever fires is the path.
    from yunshu_engine.arch.qwen4.kernels import qwen4_gdn
    from yunshu_engine.blocks import gdn_window

    import mlx_vlm.models.qwen3_5.language as q35_lang

    patch(gdn_window.GDNWindowRecurrence, "__call__", "gdn_window")
    patch(qwen4_gdn, "gated_delta", "gdn_kernel")
    patch(q35_lang, "gated_delta_update", "gdn_update")

    async def run_turn(messages, bracketed: bool):
        nonlocal cats
        cats = Cats()
        spanlog.records.clear()
        state["on"] = bracketed
        t0 = time.perf_counter()
        pieces: list[str] = []
        async for piece in engine.generate_stream(
            messages=messages,
            max_tokens=1,
            temperature=0,
            enable_thinking=False,
        ):
            t = piece[0] if isinstance(piece, tuple) else str(piece)
            if t:
                pieces.append(str(t))
        wall = time.perf_counter() - t0
        state["on"] = False
        mx.eval()
        return (
            "".join(pieces),
            wall,
            dict(cats.ms),
            dict(cats.calls),
            list(spanlog.records),
            list(spanlog.ple),
        )

    results = {
        "depth_target": args.depth,
        "depth_served": depth_served,
        "spans_requested": args.span_sizes,
        "engine": yunshu_engine.__file__,
        "src": args.src or str(Path(__file__).resolve().parents[2]),
    }

    # ---- turn 1: cold depth prefill, checkpoint stored ----
    reply1, cold_wall, _, _, cold_spans, cold_ple = await run_turn(
        messages1, bracketed=False
    )
    results["turn1_cold_wall_s"] = round(cold_wall, 3)
    log(f"turn1 cold done in {cold_wall:.1f}s")
    hist = messages1 + [{"role": "assistant", "content": reply1 or "ok"}]

    results["spans"] = {}
    for size in args.span_sizes:
        entry: dict = {}
        for tag, do_bracket, seed_off in (
            ("bracketed", True, 0),
            ("unbracketed", False, 1),
        ):
            content, added = build_delta(
                tok, hist, size, args.seed + size * 10 + seed_off
            )
            turn_msgs = hist + [{"role": "user", "content": content}]
            out, wall, ms, calls, spans, ple = await run_turn(turn_msgs, do_bracket)
            entry[tag] = {
                "added_tokens": added,
                "wall_ms": round(wall * 1e3, 3),
                "cats_ms": {k: round(v, 4) for k, v in ms.items()},
                "cats_calls": calls,
                "fn_spans": spans,
                "fn_ple": ple,
            }
            log(
                f"span {size} {tag}: wall={entry[tag]['wall_ms']}ms "
                f"cats={ {k: round(v, 2) for k, v in ms.items()} } spans={len(spans)} ple={len(ple)}"
            )
            hist = turn_msgs + [{"role": "assistant", "content": out or "ok"}]
        # us/token from the bracketed turn (serialized attribution), plus derived categories
        b = entry["bracketed"]
        nums = {k: v for k, v in b["cats_ms"].items() if isinstance(v, (int, float))}
        upt = {cat: round(v * 1e3 / b["added_tokens"], 2) for cat, v in nums.items()}
        if all(k in nums for k in ("qsa_total", "indexer_total", "qsa_attn")):
            upt["qsa_proj"] = round(
                (nums["qsa_total"] - nums["indexer_total"] - nums["qsa_attn"])
                * 1e3
                / b["added_tokens"],
                2,
            )
        if all(k in nums for k in ("model_forward", "layer")):
            # model_forward minus the layer brackets = the per-span glue outside the layers
            upt["layer_vs_model"] = round(
                (nums["model_forward"] - nums["layer"]) * 1e3 / b["added_tokens"], 2
            )
        u = entry["unbracketed"]
        if u["fn_spans"]:
            wait_ms = sum(s["wait_ms"] for s in u["fn_spans"])
            submit_ms = sum(s["submit_ms"] for s in u["fn_spans"])
            span_len = sum(s["len"] for s in u["fn_spans"]) or b["added_tokens"]
            upt["span_wait"] = round(wait_ms * 1e3 / span_len, 2)
            upt["span_submit"] = round(submit_ms * 1e3 / span_len, 2)
        if u["fn_ple"]:
            upt["ple_wait"] = round(
                sum(p["ple_wait_ms"] for p in u["fn_ple"])
                * 1e3
                / (
                    u["fn_spans"]
                    and sum(s["len"] for s in u["fn_spans"])
                    or b["added_tokens"]
                ),
                2,
            )
        entry["us_per_token"] = upt
        results["spans"][str(size)] = entry

    for obj, name, orig in patches:
        setattr(obj, name, orig)
    drv.removeHandler(spanlog)

    Path(args.out).write_text(json.dumps(results, indent=1))
    log(f"wrote {args.out}")
    for size, entry in results["spans"].items():
        log(f"span {size} us/token: {entry['us_per_token']}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="")
    ap.add_argument("--model", required=True)
    ap.add_argument("--depth", type=int, required=True)
    ap.add_argument("--spans", default="512,2048")
    ap.add_argument("--apc-dir", default="")
    ap.add_argument("--seed", type=int, default=81001)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.span_sizes = [int(x) for x in a.spans.split(",")]
    sys.exit(asyncio.run(main(a)))
