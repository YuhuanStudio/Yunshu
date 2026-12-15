"""Bisect the T>1 vs T=1 difference of the generic layer on DeepSeek-V4-Flash (teacher forced, per op).

  bigmoe_window_bisect.py MODEL OUT.json [--k 4] [--windows 3]

One full load. A greedy T=1 continuation records the output of every Block / attention / MoE / gate / SwitchGLU /
shared-expert call (the reference, one decode step per token). The same tokens then run as windows of k positions
through a fresh cache in four arms: ``stock`` (upstream, no yunshu patch), ``window`` (the generic layer's decode
window: hc_rows + window_rows installed and ``window_if`` active), ``tokenwise`` (window plus the routed-expert
exact branch disabled, so SwitchGLU runs the T=1 call per position), ``window_exact`` (window plus
tokenwise MoE projections AND per-op reference), each op compared bitwise with the T=1 output of the same token
(window arm is also compared at the logits). Prints, per arm and op, bitwise-equal / total over layers x windows,
the first differing op of every window and the max abs difference. GPU: submit through gpuq.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402

OPS: list[tuple[str, int, object]] = []
ACTIVE = [False]


def heartbeat() -> None:
    """gpuq kills a job that prints nothing for 10 minutes; a slow load must still look alive."""
    import threading

    def beat():
        while True:
            time.sleep(60)
            print("heartbeat", flush=True)

    threading.Thread(target=beat, daemon=True).start()


def arrays_of(out):
    if isinstance(out, mx.array):
        return out
    if isinstance(out, (tuple, list)) and out and isinstance(out[0], mx.array):
        return (
            out[-1]
            if len(out) > 1 and out[0].dtype in (mx.int32, mx.uint32)
            else out[0]
        )
    return None


def install_hooks(model):
    from mlx_vlm.models.deepseek_v4 import language as L
    from mlx_vlm.models.switch_layers import SwitchGLU

    lm = model.language_model
    layers = lm.model.layers
    ids = {}
    for i, b in enumerate(layers):
        for name, mod in (
            ("block", b),
            ("attn", b.attn),
            ("moe", b.ffn),
            ("gate", b.ffn.gate),
            ("switch", b.ffn.switch_mlp),
            ("shared", b.ffn.shared_experts),
        ):
            ids[id(mod)] = (name, i)
    saved = []

    def wrap(cls):
        orig = cls.__dict__.get("__call__") or getattr(cls, "__call__")

        def call(self, *a, **kw):
            out = orig(self, *a, **kw)
            tag = ids.get(id(self))
            if ACTIVE[0] and tag is not None:
                arr = arrays_of(out)
                if arr is not None:
                    OPS.append((tag[0], tag[1], arr))
            return out

        saved.append((cls, cls.__dict__.get("__call__")))
        cls.__call__ = call

    for cls in (
        L.DeepseekV4Block,
        L.LocalAttention,
        L.CompressedAttention,
        L.SparseCompressedAttention,
        L.DeepseekV4MoE,
        L.MoEGate,
        SwitchGLU,
        L.DeepseekV4MLP,
    ):
        wrap(cls)
    return saved


def run_ref(lm, vc, ids, n_new):
    cache = vc.make_prompt_cache(lm)
    o = lm(mx.array(ids)[None], cache=cache)
    l = (o.logits if hasattr(o, "logits") else o)[0, -1]
    mx.eval(l)
    seq, ref, logits = [], [], []
    for _ in range(n_new):
        t = int(mx.argmax(l))
        seq.append(t)
        OPS.clear()
        ACTIVE[0] = True
        o = lm(mx.array([[t]]), cache=cache)
        l = (o.logits if hasattr(o, "logits") else o)[0, -1].astype(mx.float32)
        mx.eval(l, [x[2] for x in OPS])
        ACTIVE[0] = False
        ref.append([(a, b, c) for a, b, c in OPS])
        logits.append(l)
    return seq, ref, logits


def pos_axis(w, r, k):
    if w.ndim != r.ndim:
        return None
    for ax in range(w.ndim):
        if w.shape[ax] == k and r.shape[ax] == 1:
            rest = all(w.shape[i] == r.shape[i] for i in range(w.ndim) if i != ax)
            if rest:
                return ax
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--windows", type=int, default=3)
    ap.add_argument("--ctx", type=int, default=300)
    a = ap.parse_args()
    heartbeat()
    k = a.k
    from mlx_vlm.models import cache as vc
    from mlx_vlm.utils import load

    from yunshu_engine.kernels import hc_rows, window_rows
    from yunshu_engine.kernels.window_rows import window_if

    model, processor = load(a.model)
    lm = model.language_model
    tok = getattr(processor, "tokenizer", processor)
    text = open(str(host.BUILD_ROOT / "kld-corpus/v1/code-8k-0.txt")).read()
    ids = tok.encode(text)[: a.ctx]
    install_hooks(model)
    n_new = k * a.windows
    seq, ref, ref_logits = run_ref(lm, vc, ids, n_new)
    print(
        "reference done",
        n_new,
        "tokens; ops per token",
        dict(collections.Counter(n for n, _, _ in ref[0])),
        flush=True,
    )
    import mlx_vlm.models.fast_ops as fo
    import mlx_vlm.models.quantized_verifier as qv

    def run_arm(name, window, tokenwise):
        saved = []
        if tokenwise:
            for mod, attr in (
                (fo, "exact_affine_switch_gate_up"),
                (qv, "exact_quantized_switch_linear"),
            ):
                saved.append((mod, attr, getattr(mod, attr)))
                setattr(mod, attr, lambda *x, **y: None)
        try:
            cache = vc.make_prompt_cache(lm)
            o = lm(mx.array(ids)[None], cache=cache)
            mx.eval((o.logits if hasattr(o, "logits") else o)[0, -1])
            stat = collections.defaultdict(lambda: [0, 0, 0.0])
            first = []
            logit_eq = 0
            for w in range(a.windows):
                OPS.clear()
                ACTIVE[0] = True
                toks = mx.array([seq[w * k : (w + 1) * k]])
                if window:
                    with window_if(k):
                        o = lm(toks, cache=cache)
                else:
                    o = lm(toks, cache=cache)
                W = (o.logits if hasattr(o, "logits") else o)[0].astype(mx.float32)
                mx.eval(W, [x[2] for x in OPS])
                ACTIVE[0] = False
                ops = list(OPS)
                for j in range(k):
                    logit_eq += int(bool(mx.array_equal(W[j], ref_logits[w * k + j])))
                first_w = None
                # Align by (op, layer, occurrence), not by call index: an op that runs a different number of
                # times in the window path must not shift every later comparison (the first run compared only
                # layer-0 attention for this reason). Unmatched / shape-mismatched ops are counted, not dropped.
                rkeys = []
                for rops in ref[w * k : (w + 1) * k]:
                    cnt = collections.Counter()
                    d = {}
                    for rn, rl, ra in rops:
                        d[(rn, rl, cnt[(rn, rl)])] = ra
                        cnt[(rn, rl)] += 1
                    rkeys.append(d)
                seen = collections.Counter()
                for nm, ly, arr in ops:
                    key = (nm, ly, seen[(nm, ly)])
                    seen[(nm, ly)] += 1
                    for j in range(k):
                        r = rkeys[j].get(key)
                        if r is None:
                            stat[nm + ":unmatched"][1] += 1
                            continue
                        ax = pos_axis(arr, r, k)
                        if ax is None:
                            stat[nm + ":noaxis"][1] += 1
                            continue
                        sl = [slice(None)] * arr.ndim
                        sl[ax] = slice(j, j + 1)
                        x = arr[tuple(sl)]
                        eq = bool(mx.array_equal(x, r))
                        st = stat[nm]
                        st[0] += int(eq)
                        st[1] += 1
                        if not eq:
                            if x.dtype != mx.int32 and x.dtype != mx.uint32:
                                st[2] = max(
                                    st[2],
                                    float(
                                        mx.max(
                                            mx.abs(
                                                x.astype(mx.float32)
                                                - r.astype(mx.float32)
                                            )
                                        )
                                    ),
                                )
                            if first_w is None:
                                first_w = (w, j, nm, ly)
                first.append(first_w)
            res = dict(
                ops={
                    n: dict(equal=v[0], total=v[1], max_abs=v[2])
                    for n, v in stat.items()
                },
                first_diff_per_window=first,
                logits_equal=f"{logit_eq}/{k * a.windows}",
            )
            print(name, json.dumps(res), flush=True)
            return res
        finally:
            for mod, attr, fn in saved:
                setattr(mod, attr, fn)

    out = dict(model=a.model, k=k, ctx=len(ids), arms={})
    out["arms"]["stock"] = run_arm("stock", False, False)
    out["arms"]["stock_tokenwise_moe"] = run_arm("stock_tokenwise_moe", False, True)
    hc_rows.install(lm)
    window_rows.install()
    window_rows.mark(lm)
    out["arms"]["window"] = run_arm("window", True, False)
    out["arms"]["window_tokenwise_moe"] = run_arm("window_tokenwise_moe", True, True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("complete", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
