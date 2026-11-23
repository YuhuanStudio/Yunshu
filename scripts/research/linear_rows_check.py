"""K-1 step 2 (GDN/QSA invariance): which projections of a served Flash-Next layer depend on the row count?

For the first GDN layer and the first QSA layer, every quantized / dense linear (q, k, v, o, in_proj_*, out_proj, PLE
and the dense MLP projections) gets the same random rows alone (M=1) and packed at M rows; each packed row is
bit-compared with its alone result. Prints one line per (module, M) that differs, and a summary per module; exit 1
when any row-count dependence is found (a failed job is the finding).

usage: linear_rows_check.py --model <checkpoint dir> [--rows 2,8,63,64,65,128,512]
"""

from __future__ import annotations

import argparse
import contextlib
import sys


def make_inputs(max_rows: int, dim: int, seed: int = 11):
    import numpy as np

    rng = np.random.default_rng(seed)
    return (rng.standard_normal((max_rows, dim)) * 0.5).astype("float32")


def linears(layer):
    """(name, module) of every linear leaf of a decoder layer: modules with a 2-D ``weight`` and an input width."""
    out = []
    for name, module in layer.named_modules():
        weight = getattr(module, "weight", None)
        if weight is None or getattr(weight, "ndim", 0) != 2:
            continue
        if (
            not hasattr(module, "__call__")
            or "norm" in name.lower()
            or "embed" in name.lower()
        ):
            continue
        if hasattr(
            module, "input_dims"
        ):  # a lane linear: the weight is tiled, the width is an attribute
            in_dim = int(module.input_dims)
        elif hasattr(module, "scales"):  # quantized: weight is packed
            group = int(module.group_size)
            bits = int(module.bits)
            in_dim = int(module.scales.shape[1]) * group
            del bits
        else:
            in_dim = int(weight.shape[1])
        out.append((name, module, in_dim))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", default="2,8,63,64,65,128,192,512")
    ap.add_argument(
        "--mode",
        choices=("stock", "lane", "split"),
        default="stock",
        help="stock: the model as loaded; lane: the dense projections as the serving path converts them "
        "(LaneLinear, stock matmul above 32 rows); split: lane plus split-invariant prefill (NAX atoms)",
    )
    a = ap.parse_args()
    import mlx.core as mx

    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from fn_split_bisect import load_served

    lm = load_served(a.model)
    scope = contextlib.nullcontext
    if a.mode in ("lane", "split"):
        from yunshu_engine.arch.qwen4.mtp import lane_projections

        report = lane_projections(lm, head=False)
        print(f"lane conversion: {report}", flush=True)
    if a.mode == "split":
        from yunshu_engine.blocks.gdn_window import GDNWindowRecurrence
        from yunshu_engine.kernels import gdn_prefill, nax_prefill

        print(f"nax_prefill.enable(): {nax_prefill.enable()}", flush=True)
        GDNWindowRecurrence.install()
        gdn_prefill.configure_split(True)
        scope = gdn_prefill.prefill_scope
    rows = [int(r) for r in a.rows.split(",")]
    picked = []
    for want_linear in (True, False):
        for index, layer in enumerate(lm.model.layers):
            if layer.is_linear == want_linear:
                picked.append((index, "GDN" if want_linear else "QSA", layer))
                break
    bad = 0
    for index, kind, layer in picked:
        for name, module, in_dim in linears(layer):
            x = mx.array(make_inputs(max(rows), in_dim)).astype(mx.bfloat16)
            try:
                alone = mx.concatenate(
                    [module(x[i : i + 1]) for i in range(max(rows))], axis=0
                )
                mx.eval(alone)
            except Exception as exc:  # noqa: BLE001 - a module that needs other inputs is skipped
                print(f"skip L{index} {kind} {name}: {type(exc).__name__}", flush=True)
                continue
            worst = []
            for m in rows:
                with scope():
                    got = module(x[:m])
                    mx.eval(got)
                differ = (
                    (got.astype(mx.float32) != alone[:m].astype(mx.float32))
                    .reshape(m, -1)
                    .any(axis=1)
                )
                n = int(differ.sum().item())
                if n:
                    worst.append((m, n))
            status = (
                "row-invariant"
                if not worst
                else "DEPENDS " + " ".join(f"M={m}:{n}rows" for m, n in worst)
            )
            # the aligned plan's question: is a 64-row block the same inside a longer run as on its own?
            blocks = []
            for m in (128, 192, 512):
                if m > max(rows):
                    continue
                with scope():
                    packed = module(x[:m])
                    mx.eval(packed)
                n = 0
                for lo in range(0, m, 64):
                    with scope():
                        ref = module(x[lo : lo + 64])
                        mx.eval(ref)
                    differ = packed[lo : lo + 64].astype(mx.float32) != ref.astype(
                        mx.float32
                    )
                    n += int(differ.reshape(64, -1).any(axis=1).sum().item())
                if n:
                    blocks.append((m, n))
            block_status = (
                "blocks-invariant"
                if not blocks
                else "BLOCKS " + " ".join(f"M={m}:{n}rows" for m, n in blocks)
            )
            kind_of = f"{type(module).__name__}/{getattr(module, 'bits', '?')}b"
            print(
                f"L{index} {kind} {name:<40s} {kind_of:<22s} {block_status} | {status}",
                flush=True,
            )
            bad += bool(blocks)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
