"""Op-level T-invariance replay for a generic-family checkpoint (mlx_lm or mlx_vlm), stock forward.

Record pass: T=1 greedy decode; every hooked op records (args, kwargs, output) per call.
Replay passes (one op set each): the same tokens in windows of k; each active op is run ONCE on the concatenated
recorded T=1 inputs of the window, compared bitwise with the recorded T=1 outputs, and the recorded outputs are
returned (trajectory stays the T=1 one). Ops: Linear/QuantizedLinear, as_linear, RMSNorm, scaled_dot_product_attention,
and attention / MLP / decoder-layer composite modules.
Usage: gspec_window_ops.py MODEL_DIR [--fix] [out=FILE]; --fix installs kernels/window_rows (the probe then shows what remains)."""

import collections
import functools
import json
import re
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

N_NEW = 24
KS = (2, 4)
MODE = {"m": "off", "k": 1, "active": set()}
REC = collections.defaultdict(list)  # key -> [(args, kwargs, out)]
PTR = collections.defaultdict(int)
SEEN = collections.Counter()  # per-forward call index per (group, label)
RES = collections.defaultdict(
    lambda: [0, 0, 0.0]
)  # (k, group, label) -> [calls, equal, max_abs]
ERR = collections.defaultdict(str)
NAMES = {}
COMPOSITE = re.compile(
    r"Attention|MLP|Mlp|DecoderLayer|TransformerBlock|Block$|Mixer|MoE|Gate"
)
SHRINK = {"conv": 3}  # conv1d windows carry kernel-1 extra input rows


def is_tok(a, n, axis=1):
    return (
        isinstance(a, mx.array)
        and a.ndim == 3
        and a.shape[0] == 1
        and a.shape[axis] == n
    )


def flat(o):
    if isinstance(o, (tuple, list)):
        return [y for x in o for y in flat(x)]
    return [o]


def cat_outs(outs, axis):
    first = outs[0]
    if isinstance(first, (tuple, list)):
        return tuple(cat_outs([o[i] for o in outs], axis) for i in range(len(first)))
    if (
        isinstance(first, mx.array)
        and first.ndim == axis + 2
        and first.shape[axis] == 1
    ):
        return mx.concatenate(list(outs), axis=axis)
    return None  # not token-shaped (cache offsets, ...): not compared


def compare(out, ref):
    eq, mad = True, 0.0
    for a, b in zip(flat(out), flat(ref), strict=False):
        if b is None or not isinstance(a, mx.array) or not isinstance(b, mx.array):
            continue
        if a.shape != b.shape:
            return False, float("inf")
        d = mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)))
        mx.eval(d)
        mad = max(mad, float(d))
        eq = eq and mad == 0.0
    return eq, mad


def hook(group, label_of, fn, axis=1, shrink=0):
    """Wrap fn(obj, x, *rest, **kw); the token array is args[0] (axis 1), or q for sdpa (axis 2)."""

    @functools.wraps(fn)
    def wrapped(obj, *args, **kw):
        m = MODE["m"]
        if m == "off" or not args or not isinstance(args[0], mx.array):
            return fn(obj, *args, **kw)
        L = args[0].shape[axis] - shrink if args[0].ndim > axis else None
        label = label_of(obj)
        idx = SEEN[(group, label)]
        SEEN[(group, label)] += 1
        key = (group, label, idx)
        if m == "record":
            out = fn(obj, *args, **kw)
            if L == 1:
                REC[key].append((args, kw, out))
            return out
        k = MODE["k"]
        if group not in MODE["active"] or k != L or k == 1:
            return fn(obj, *args, **kw)
        p = PTR[key]
        recs = REC[key][p : p + k]
        if len(recs) < k:
            return fn(obj, *args, **kw)
        PTR[key] = p + k
        new_args = list(args)
        if (
            group == "conv"
        ):  # the window's padded input: the first recorded row, then each next row's newest
            new_args[0] = mx.concatenate(
                [recs[0][0][0]] + [r[0][0][:, -1:] for r in recs[1:]], axis=1
            )
        elif (
            group == "ssm"
        ):  # token arrays (hidden, B, C, dt) of every recorded position; state of the first
            for i in (0, 2, 3, 5):
                new_args[i] = mx.concatenate([r[0][i] for r in recs], axis=1)
        elif (
            group == "sdpa"
        ):  # q of every recorded position, keys/values of the last one (longest), the window mask
            new_args[0] = mx.concatenate([r[0][0] for r in recs], axis=2)
            new_args[1], new_args[2] = recs[-1][0][1], recs[-1][0][2]
        else:
            for i, a in enumerate(args):
                if is_tok(a, k, axis):
                    new_args[i] = mx.concatenate([r[0][i] for r in recs], axis=axis)
        ref = cat_outs([r[2] for r in recs], 2 if group == "sdpa" else axis)
        if group == "ssm":  # (y per position, state after the last one)
            ref = (mx.concatenate([r[2][0] for r in recs], axis=1), recs[-1][2][1])
        try:
            out = fn(obj, *new_args, **kw)
        except Exception as e:  # noqa: BLE001
            ERR[(k, group, label)] = repr(e)[:160]
            return fn(obj, *args, **kw)
        eq, mad = compare(out, ref)
        r = RES[(k, group, f"{label}#{idx}" if group == "sdpa" else label)]
        r[0] += 1
        r[1] += int(eq)
        r[2] = max(r[2], mad)
        return ref if ref is not None else out

    return wrapped


def load(path):
    if path.startswith("tiny:"):
        import gspec_tiny

        return gspec_tiny.build(path[5:])
    try:
        from mlx_vlm.utils import load as vload

        model, proc = vload(path)
        return (
            getattr(model, "language_model", model),
            getattr(proc, "tokenizer", proc),
            "mlx_vlm",
        )
    except Exception as e:  # noqa: BLE001
        print("mlx_vlm load failed:", repr(e)[:200], flush=True)
        from mlx_lm.utils import load as lload

        model, tok = lload(path)
        return model, tok, "mlx_lm"


def new_cache(lm):
    if hasattr(lm, "make_cache"):
        return lm.make_cache()
    from mlx_lm.models.cache import make_prompt_cache

    return make_prompt_cache(lm)


def install(lm):
    lab = lambda o: NAMES.get(id(o), type(o).__name__)  # noqa: E731
    nn.Linear.__call__ = hook("linear", lab, nn.Linear.__call__)
    nn.QuantizedLinear.__call__ = hook("linear", lab, nn.QuantizedLinear.__call__)
    nn.QuantizedEmbedding.as_linear = hook(
        "as_linear", lab, nn.QuantizedEmbedding.as_linear
    )
    nn.Embedding.as_linear = hook("as_linear", lab, nn.Embedding.as_linear)
    nn.RMSNorm.__call__ = hook("rmsnorm", lab, nn.RMSNorm.__call__)
    nn.Conv1d.__call__ = hook("conv", lab, nn.Conv1d.__call__, shrink=SHRINK["conv"])
    for mod in list(
        sys.modules.values()
    ):  # every import site of the shared mamba-style ssm update
        fn = getattr(mod, "ssm_update", None)
        if callable(fn) and getattr(mod, "__name__", "").endswith(("ssm", "language")):
            h = hook(
                "ssm", lambda o: "ssm_update", lambda _o, *a, _fn=fn, **k: _fn(*a, **k)
            )
            mod.ssm_update = lambda *a, _h=h, **k: _h(None, *a, **k)
    stock = mx.fast.scaled_dot_product_attention
    sdpa = hook("sdpa", lambda o: "sdpa", lambda _o, *a, **k: stock(*a, **k), axis=2)
    mx.fast.scaled_dot_product_attention = lambda *a, **k: sdpa(None, *a, **k)
    types = {}
    for _, m in lm.named_modules():
        t = type(m)
        if (
            COMPOSITE.search(t.__name__)
            and not t.__module__.startswith("mlx.nn")
            and "__call__" in t.__dict__
        ):
            layer = re.search(r"DecoderLayer|TransformerBlock|Block$", t.__name__)
            n = t.__name__
            types[t] = (
                "layer"
                if layer
                else "attn"
                if "Attention" in n
                else "mixer"
                if "Mixer" in n
                else "gate"
                if "Gate" in n
                else "moe"
                if "MoE" in n
                else "mlp"
            )
    for t, g in types.items():
        t.__call__ = hook(g, lab, t.__dict__["__call__"])
    print("composites:", {t.__name__: g for t, g in types.items()}, flush=True)


def main(path, out_path, fix):
    lm, tok, _via = load(path)
    if fix:
        from yunshu_engine.kernels import window_rows, window_ssm

        window_rows.install()
        print(
            "window_rows marked",
            window_rows.mark(lm),
            "window_ssm",
            window_ssm.mark(lm),
            flush=True,
        )
    lg = lambda o: o.logits if hasattr(o, "logits") else o  # noqa: E731
    for n, m in lm.named_modules():
        NAMES[id(m)] = n
    install(lm)
    ids = tok.encode(Path(__file__).read_text()[:1800])[:300]

    def fwd(toks, cache):
        SEEN.clear()
        if fix and MODE["m"] == "replay":
            with window_rows.window():
                return lg(lm(mx.array([toks]), cache=cache))
        return lg(lm(mx.array([toks]), cache=cache))

    cache = new_cache(lm)
    l = fwd(ids, cache)[0, -1]
    mx.eval(l)
    MODE["m"] = "record"
    seq = []
    for _ in range(N_NEW):
        t = int(mx.argmax(l))
        seq.append(t)
        l = fwd([t], cache)[0, -1]
        mx.eval(l)
    MODE["m"] = "off"
    print("recorded keys", len(REC), flush=True)
    passes = {
        "leaves": {"linear", "as_linear", "rmsnorm", "sdpa", "conv", "ssm"},
        "composite": {"attn", "mlp", "mixer", "gate", "moe"},
        "layer": {"layer"},
    }
    for pname, active in passes.items():
        for k in KS:
            PTR.clear()
            cache = new_cache(lm)
            MODE["m"] = "off"
            mx.eval(fwd(ids, cache)[0, -1])
            MODE.update(m="replay", k=k, active=active)
            i = 0
            try:
                while i + k <= N_NEW:
                    mx.eval(fwd(seq[i : i + k], cache))
                    i += k
            except Exception as e:  # noqa: BLE001
                print("PASS FAILED", pname, k, repr(e)[:300], flush=True)
            MODE["m"] = "off"
            print("done", pname, k, flush=True)
    agg = collections.defaultdict(lambda: [0, 0, 0.0])
    for (k, g, name), (c, e, m) in RES.items():
        a = agg[(k, g, re.sub(r"\.\d+\.", ".N.", name))]
        a[0] += c
        a[1] += e
        a[2] = max(a[2], m)
    rows = [
        {
            "k": k,
            "group": g,
            "op": n,
            "calls": c,
            "bitwise_equal_calls": e,
            "max_abs": m,
        }
        for (k, g, n), (c, e, m) in sorted(agg.items())
    ]
    if out_path:
        Path(out_path).write_text(
            json.dumps(
                {
                    "model": path,
                    "fix": fix,
                    "rows": rows,
                    "errors": {str(k): v for k, v in ERR.items()},
                },
                indent=1,
            )
        )
    for r in rows:
        flag = "" if r["bitwise_equal_calls"] == r["calls"] else "  <-- DIFF"
        print(
            r["k"],
            r["group"],
            r["op"],
            r["calls"],
            r["bitwise_equal_calls"],
            f"{r['max_abs']:.4g}",
            flag,
        )
    for k, v in ERR.items():
        print("ERR", k, v)


if __name__ == "__main__":
    args = [
        a for a in sys.argv[1:] if not a.startswith("--") and not a.startswith("out=")
    ]
    main(
        args[0],
        next((a[4:] for a in sys.argv if a.startswith("out=")), ""),
        "--fix" in sys.argv,
    )
