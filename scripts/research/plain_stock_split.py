#!/usr/bin/env python3
"""Same-method decode-step decomposition: stock mlx-lm vs stock mlx-vlm vs the Yunshu-patched mlx-vlm model.

kinds: lm (mlx_lm.load), vlm (mlx_vlm.load, untouched), engine (mlx_vlm.load + Yunshu kernels/lane/ragged cache).
One bare decode step = model(1 token, cache) -> argmax (``--tail``: + the log-softmax normalisation mlx-lm's
generate_step runs). Rows: pipelined ms/step (async_eval of step n+1 before eval of n), and with the interposer
(DYLD_INSERT_LIBRARIES=libmetalrt_trace.dylib) per-step dispatches, GPU busy/idle and the per-kernel table.
``--no-interposer`` times only (the interposer slows dispatch). Fails closed: nonzero when a row has no steps.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def op_class(name: str) -> str:
    """Bucket a Metal kernel name into an op class for the diff table."""
    n = name.lower()
    rules = [
        ("gather_qmm", ("gather_qmv", "gather_qmm", "switch_gate_up", "switch_down")),
        ("gdn", ("gated_delta", "gdn", "conv1d", "ssm")),
        ("attention", ("sdpa", "ragged_attn", "attn", "steel_attention")),
        ("qmv", ("affine_qmv", "affine_qmm", "qmv", "qmm", "lane")),
        ("norm", ("rms", "layer_norm", "layernorm")),
        ("rope", ("rope",)),
        ("sort_topk", ("sort", "argpart", "topk", "partition")),
        ("copy", ("copy", "gg1", "gg2", "gg3", "gg_")),
        ("router", ("block_softmax", "softmax_precise", "gather_axis")),
        ("sampling", ("argmax", "arg_reduce", "logsumexp")),
        (
            "elementwise",
            ("sigmoid", "silu", "vv_", "vs_", "sv_", "multiply", "add", "cv2"),
        ),
    ]
    for cls, keys in rules:
        if any(k in n for k in keys):
            return cls
    return "other"


def class_table(prof: dict) -> dict:
    """{op_class: (count, total_us)} from a metalrt_profile dict (``top`` rows)."""
    out: dict[str, list[float]] = defaultdict(lambda: [0, 0.0])
    for r in prof.get("top", []):
        c = out[op_class(r["name"])]
        c[0] += r["count"]
        c[1] += r["total_us"]
    return {k: (int(v[0]), v[1]) for k, v in out.items()}


def diff_tables(a: dict, b: dict) -> list[tuple[str, int, float, int, float]]:
    """Rows (class, count_a, us_a, count_b, us_b) over the union of classes, sorted by |us_b - us_a|."""
    rows = []
    for k in set(a) | set(b):
        ca, ua = a.get(k, (0, 0.0))
        cb, ub = b.get(k, (0, 0.0))
        rows.append((k, ca, ua, cb, ub))
    return sorted(rows, key=lambda r: -abs(r[4] - r[2]))


def prim_counts(dot: str) -> dict:
    """Primitive-name histogram of an ``export_to_dot`` graph (one ``label`` per non-input node)."""
    out: dict[str, int] = defaultdict(int)
    for m in re.finditer(r'label\s*=\s*"([^"]+)"', dot):
        out[m.group(1)] += 1
    return dict(out)


def load_model(kind: str, path: str, stock: bool = False):
    """Returns (callable lm, make_cache) for the kind."""
    if kind == "lm":
        from mlx_lm import load
        from mlx_lm.models.cache import make_prompt_cache

        model, _ = load(path)
        return model, lambda: make_prompt_cache(model), lambda t, c: model(t, cache=c)
    from mlx_vlm import load

    model, _ = load(path)
    lm = model.language_model
    if kind == "engine":
        from yunshu_engine.arch.qwen35.hooks import _is_qwen35_attention
        from yunshu_engine.blocks import kv as ragged_kv
        from yunshu_engine.kernels import omlx
        from yunshu_engine.kernels.batch_invariant import install as install_invariant

        omlx.apply()
        install_invariant(lm, providers=omlx.invariant_providers())
        ragged_kv.register_attention_patcher(
            _is_qwen35_attention,
            ragged_kv.patch_qwen35_attention,
            ragged_kv.patch_qwen35_verify,
        )
        ragged_kv.install(lm)
        ragged_kv.set_dense_lane(True)
    return lm, lm.make_cache, lambda t, c: lm(t, cache=c).logits


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["lm", "vlm", "engine"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--tail", action="store_true")
    ap.add_argument("--no-interposer", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    import mlx.core as mx
    from metalrt_step_profile import DYLIB, Tracer

    _, make_cache, fwd = load_model(a.kind, a.model)
    ids = [(i * 7919) % 100000 + 1000 for i in range(a.ctx + 8)]
    cache = make_cache()
    for s in range(0, a.ctx, 512):
        fwd(mx.array(ids[s : min(s + 512, a.ctx)])[None], cache)
        mx.eval([c.state for c in cache])
    tok = mx.array(ids[a.ctx : a.ctx + 1])[None]

    def step(prev):
        lg = fwd(tok if prev is None else prev[None], cache)[:, -1, :]
        if a.tail:
            lg = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        return mx.argmax(lg, axis=-1)

    y = step(None)
    mx.eval(y)
    for _ in range(8):
        y = step(y)
        mx.eval(y)
    mx.synchronize()
    runs = []
    for _ in range(3):
        t0 = time.perf_counter()
        nxt = step(y)
        mx.async_eval(nxt)
        for _ in range(a.steps):
            cur = nxt
            nxt = step(cur)
            mx.async_eval(nxt)
            mx.eval(cur)
        mx.eval(nxt)
        runs.append((time.perf_counter() - t0) * 1e3 / (a.steps + 1))
    ms = statistics.median(runs)
    build, enc, wait = [], [], []
    for _ in range(a.steps):
        t0 = time.perf_counter()
        y = step(y)
        t1 = time.perf_counter()
        mx.async_eval(y)
        t2 = time.perf_counter()
        mx.eval(y)
        t3 = time.perf_counter()
        build.append((t1 - t0) * 1e3)
        enc.append((t2 - t1) * 1e3)
        wait.append((t3 - t2) * 1e3)
    import os
    import tempfile

    dot = os.path.join(tempfile.mkdtemp(), "g.dot")
    with open(dot, "w") as f:
        mx.export_to_dot(f, step(y))
    nodes = prim_counts(Path(dot).read_text())
    row = {
        "kind": a.kind,
        "tail": a.tail,
        "ctx": a.ctx,
        "ms_step": round(ms, 3),
        "tok_s": round(1e3 / ms, 1),
        "runs_ms": [round(r, 3) for r in runs],
        "serial_build_ms": round(statistics.median(build), 3),
        "serial_encode_ms": round(statistics.median(enc), 3),
        "serial_wait_ms": round(statistics.median(wait), 3),
        "graph_nodes": sum(nodes.values()),
        "graph_prims": dict(sorted(nodes.items(), key=lambda kv: -kv[1])[:25]),
    }
    if not a.no_interposer:
        tr = Tracer(DYLIB)
        tr.begin()
        nxt = step(y)
        mx.async_eval(nxt)
        for _ in range(a.steps):
            cur = nxt
            nxt = step(cur)
            mx.async_eval(nxt)
            mx.eval(cur)
        mx.eval(nxt)
        mx.synchronize()
        t = tr.end()
        if t["cbs"] == 0:
            sys.exit("interposer saw zero command buffers")
        n = a.steps + 1
        row.update(
            dispatches_step=round(t["dispatches"] / n, 1),
            cbs_step=round(t["cbs"] / n, 1),
            busy_ms=round(t["busy_union_ms"] / n, 3),
            idle_ms=round(t["idle_between_cb_ms"] / n, 3),
        )
        tr.cap_begin()
        y2 = step(y)
        mx.eval(y2)
        mx.synchronize()
        if tr.cap_end() == 0:
            sys.exit("capture recorded zero dispatches")
        prof = tr.profile(60)
        row["per_kernel"] = prof
        row["classes"] = class_table(prof)
        row["sum_kernel_us"] = prof.get("sum_kernel_us")
        row["dispatches_captured"] = prof.get("dispatches")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(row, indent=1))
    print(json.dumps({k: v for k, v in row.items() if k != "per_kernel"}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
