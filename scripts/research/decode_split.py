"""Synchronous per-category decode-step timing of Qwen4 at several row counts, oMLX side, plus the table (GPU; submit through gpuq).

    omlx : PYTHONPATH=<omlx-deps>:<tree>/python python decode_split.py omlx --model DIR --omlx-src DIR --rows 1 4 8 --out OUT.json
    table: python decode_split.py table --ours sync1.json sync4.json sync8.json --omlx OUT.json

Ours comes from ``concurrent_step_split.py --mode sync`` (one wrapped call per layer per category; hc is norm + project). The oMLX arm prefills one
prompt per row on ``make_cache()``, merges the rows into batch caches the way oMLX's scheduler does (``_merge_caches``), and times each decode step
with every gdn / qsa / moe / hc / ple module call wrapped in eval + synchronize + perf_counter. Both arms pay the same per-call sync cost; the
calibration (an empty wrapped call) is reported so the per-row slope, not the level, is what is compared. Fails closed on a category that never ran.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

CATS = ("gdn", "qsa", "moe", "hc", "ple")
CODE = (
    "Write a complete Python module that implements a thread-safe LRU cache with type hints, "
    "docstrings and unit tests. Do not stop early."
)


def median_steps(steps: list[dict]) -> dict:
    """``steps``: [{'total': s, 'cats': {c: s}, 'calls': {c: n}}] -> median ms per category, calls, total."""
    out = {"step_ms": round(statistics.median(s["total"] for s in steps) * 1e3, 3)}
    for c in CATS:
        out[c + "_ms"] = round(
            statistics.median(s["cats"].get(c, 0.0) for s in steps) * 1e3, 3
        )
        out[c + "_calls"] = statistics.median(s["calls"].get(c, 0) for s in steps)
    return out


def slopes(by_rows: dict[int, dict]) -> dict[str, float]:
    """Per-row slope of each category and the step: (ms at the most rows - ms at the fewest) / (rows difference)."""
    lo, hi = min(by_rows), max(by_rows)
    return {
        k: round((by_rows[hi][k] - by_rows[lo][k]) / (hi - lo), 3)
        for k in ["step_ms", *[c + "_ms" for c in CATS]]
    }


def ours_rows(paths: list[Path]) -> dict[int, dict]:
    """concurrent_step_split sync outputs -> the same per-category layout (hc = hc_norm + hc_project)."""
    out = {}
    for p in paths:
        d = json.loads(p.read_text())
        out[int(d["rows"])] = {
            "step_ms": d["step_ms"],
            "gdn_ms": d.get("gdn_ms", 0.0),
            "qsa_ms": d.get("qsa_ms", 0.0),
            "moe_ms": d.get("moe_ms", 0.0) + d.get("moe_verified_ms", 0.0),
            "hc_ms": d.get("hc_norm_ms", 0.0) + d.get("hc_project_ms", 0.0),
            "ple_ms": d.get("ple_ms", 0.0),
        }
    return out


def table(ours: dict[int, dict], omlx: dict[int, dict]) -> str:
    rows = sorted(set(ours) & set(omlx))
    keys = ["step_ms", *[c + "_ms" for c in CATS]]
    so, sm = slopes({r: ours[r] for r in rows}), slopes({r: omlx[r] for r in rows})
    lines = [
        "| category | "
        + " | ".join(f"ours {r}" for r in rows)
        + " | "
        + " | ".join(f"omlx {r}" for r in rows)
        + " | ours slope/row | omlx slope/row |",
        "|" + "---|" * (3 + 2 * len(rows)),
    ]
    for k in keys:
        lines.append(
            f"| {k} | "
            + " | ".join(str(ours[r][k]) for r in rows)
            + " | "
            + " | ".join(str(omlx[r][k]) for r in rows)
            + f" | {so[k]} | {sm[k]} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------- GPU side
def _arrays(obj) -> list:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    try:
        return [x for _, x in tree_flatten(obj) if isinstance(x, mx.array)]
    except Exception:  # noqa: BLE001 - an exotic argument: skip it, the op stays timed
        return [obj] if isinstance(obj, mx.array) else []


def run_omlx(args) -> dict:
    import importlib
    from types import SimpleNamespace

    import mlx.core as mx

    sys.path.insert(0, str(args.omlx_src))
    sys.path.insert(0, str(Path(__file__).parent))
    from mlx_vlm.utils import load as vlm_load
    from omlx.engine.vlm import _force_qwen4_exp_sanitize_on_load
    from omlx.utils.model_loading import maybe_apply_pre_load_patches

    od = importlib.import_module("omlx_inproc_decode")
    st = SimpleNamespace(
        mtp_enabled=False,
        vlm_mtp_enabled=False,
        dflash_enabled=False,
        moe_expert_offload_enabled=False,
        moe_expert_offload_resident_fraction=0.25,
        qwen4_ple_ssd_offload=False,
        trust_remote_code=True,
    )
    maybe_apply_pre_load_patches(str(args.model), model_settings=st, for_vlm=True)
    with _force_qwen4_exp_sanitize_on_load(args.model):
        model, proc = vlm_load(str(args.model), trust_remote_code=True, lazy=True)
    mx.eval(model.parameters())
    od.install_runtime_patches(model, with_moe=True)
    import omlx.scheduler  # noqa: F401 - installs oMLX's cache merge on mlx_lm
    from mlx_lm.generate import _merge_caches

    lm = model.language_model
    state = {"on": False, "cur": {}, "calls": {}}

    def wrap_cls(cls, cat):
        orig = cls.__call__
        if args.ablate == cat:
            # timing bound only: the mixer returns its input (same ablation as concurrent_step_split --ablate)
            def orig(self, x, *a, **k):  # noqa: ARG001
                return x

        def call(self, *a, **k):
            if not state["on"]:
                return orig(self, *a, **k)
            mx.eval(_arrays((a, k)))
            mx.synchronize()
            t = time.perf_counter()
            out = orig(self, *a, **k)
            mx.eval(_arrays(out))
            mx.synchronize()
            state["cur"][cat] = state["cur"].get(cat, 0.0) + time.perf_counter() - t
            state["calls"][cat] = state["calls"].get(cat, 0) + 1
            return out

        cls.__call__ = call

    seen: set = set()
    for layer in lm.model.layers:
        mods = [
            (layer.attn_hyper_connection, "hc"),
            (layer.mlp_hyper_connection, "hc"),
            (layer.mlp, "moe"),
        ]
        mods.append(
            (layer.linear_attn, "gdn") if layer.is_linear else (layer.self_attn, "qsa")
        )
        if "ple" in layer:
            mods.append((layer["ple"], "ple"))
        for mod, cat in mods:
            if type(mod) not in seen:
                seen.add(type(mod))
                wrap_cls(type(mod), cat)

    tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc
    ids = tok.apply_chat_template(
        [{"role": "user", "content": CODE}], add_generation_prompt=True, tokenize=True
    )
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    ids = [int(i) for i in ids]

    # calibration: an empty wrapped call costs this much (eval + synchronize on both sides)
    x = mx.zeros((4,))
    mx.eval(x)
    t = time.perf_counter()
    for _ in range(200):
        mx.eval(x)
        mx.synchronize()
        mx.eval(x + 1)
        mx.synchronize()
    calib = (time.perf_counter() - t) / 200 * 1e3

    def rows_cache(n):
        per_row = []
        for _ in range(n):
            cache = lm.make_cache()
            out = lm(mx.array(ids, dtype=mx.int32)[None], cache=cache, logits_to_keep=1)
            lg = out.logits if hasattr(out, "logits") else out
            mx.eval(lg, _arrays([c.state for c in cache]))
            per_row.append(cache)
        first = int(mx.argmax(lg[0, -1]).item())
        return _merge_caches(per_row), first

    results = {"calibration_ms_per_empty_call": round(calib, 3), "rows": {}}
    for n in args.rows:
        cache, tokn = rows_cache(n)
        cur = mx.full((n, 1), tokn, dtype=mx.int32)
        steps = []
        for i in range(args.steps + 3):
            state["on"] = i >= 3
            state["cur"], state["calls"] = {}, {}
            mx.synchronize()
            t = time.perf_counter()
            out = lm(cur, cache=cache)
            lg = out.logits if hasattr(out, "logits") else out
            cur = mx.argmax(lg[:, -1], axis=-1)[:, None].astype(mx.int32)
            mx.eval(cur)
            dt = time.perf_counter() - t
            if state["on"]:
                steps.append(
                    {
                        "total": dt,
                        "cats": dict(state["cur"]),
                        "calls": dict(state["calls"]),
                    }
                )
        state["on"] = False
        res = median_steps(steps)
        results["rows"][str(n)] = res
        print(n, res, flush=True)
        missing = [c for c in CATS if res[c + "_calls"] == 0]
        if missing:
            results["failed"] = f"categories never ran: {missing}"
            break
        # pipelined, unwrapped step time (the served shape): next graph built while the current one runs
        t = time.perf_counter()
        nxt = lm(cur, cache=cache)
        for _ in range(args.steps):
            lg = nxt.logits if hasattr(nxt, "logits") else nxt
            cur = mx.argmax(lg[:, -1], axis=-1)[:, None].astype(mx.int32)
            mx.async_eval(cur)
            nxt = lm(cur, cache=cache)
        mx.eval(cur)
        results["rows"][str(n)]["pipe_step_ms"] = round(
            (time.perf_counter() - t) / args.steps * 1e3, 3
        )
        print(n, "pipe", results["rows"][str(n)]["pipe_step_ms"], flush=True)
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("omlx")
    o.add_argument("--model", type=Path, required=True)
    o.add_argument("--omlx-src", type=Path, required=True)
    o.add_argument("--rows", type=int, nargs="+", default=[1, 4, 8])
    o.add_argument("--steps", type=int, default=30)
    o.add_argument("--ablate", choices=["none", "qsa", "gdn", "moe"], default="none")
    o.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("table")
    t.add_argument("--ours", type=Path, nargs="+", required=True)
    t.add_argument("--omlx", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "omlx":
        res = run_omlx(args)
        args.out.write_text(json.dumps(res, indent=1))
        if res.get("failed"):
            print("FAIL:", res["failed"])
            return 2
        return 0
    omlx = {int(r): v for r, v in json.loads(args.omlx.read_text())["rows"].items()}
    print(table(ours_rows(args.ours), omlx))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
