"""P-2.0: which leaf modules of a generic family compute a prompt row differently when the prompt is prefilled in two pieces?

Loads a real checkpoint through the engine (family hooks, weight remap, stock kernels: the generic layer's prefill is the
upstream forward), prefills one prompt of ``--n`` tokens as ONE piece, then again as [0, k) + [k, n) for every ``--cuts``
point (continuing on the same cache), and compares the output of every leaf module row by row, bit for bit. Calls of a
module are matched by order. Prints, per cut, the first differing module in execution order and, over all cuts, a table
of module class -> calls / differing (with the first differing name), i.e. which op classes are split dependent at the real
shapes. Rows of the first span differ only through the M-dependent kernel choice of the smaller call; rows of the second
through that and through the cache history.

usage: family_split_bisect.py --model DIR [--n 300] [--cuts 64,100,205] [--json OUT]
Goes through gpuq (the real checkpoint runs on the M5).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict


def seq_axis(shape: tuple, t: int) -> int | None:
    """The axis (0 or 1) of an output whose size is the call's sequence length ``t``, else None."""
    for ax in (1, 0):
        if len(shape) > ax and shape[ax] == t:
            return ax
    return None


def first_array(x):
    import mlx.core as mx

    if isinstance(x, mx.array):
        return x
    if isinstance(x, (tuple, list)):
        for y in x:
            r = first_array(y)
            if r is not None:
                return r
    return None


def join_spans(parts: list):
    """Join one module call's outputs of consecutive spans along the sequence axis; None when an output has none."""
    import mlx.core as mx

    axes = [seq_axis(p.shape, t) for p, t in parts]
    if any(a is None for a in axes) or len(set(axes)) != 1:
        return None
    return mx.concatenate([p for p, _ in parts], axis=axes[0])


def bits_equal(a, b) -> bool:
    import mlx.core as mx

    return a.shape == b.shape and bool(mx.array_equal(a, b))


def compare(cold: list, cut: list) -> list[tuple[str, str, bool | None]]:
    """cold / cut: per forward span, a list of (name, class, array, T). Returns (name, class, equal) in cold's call order;
    equal is None for a call whose output has no sequence axis (not compared)."""

    def keyed(span):
        seen: dict = {}
        out = {}
        for name, cls, arr, t in span:
            i = seen.get(name, 0)
            seen[name] = i + 1
            out[(name, i)] = (cls, arr, t)
        return out

    spans = [keyed(s) for s in cut]
    out = []
    for key, (cls, arr, t) in keyed(cold[0]).items():
        parts = [sp.get(key) for sp in spans]
        if any(p is None for p in parts):
            # a call one of the spans never made: the module is shape- or history-dependent in WHETHER it runs
            out.append((key[0], cls, None))
            continue
        joined = join_spans([(p[1], p[2]) for p in parts])
        if joined is None or seq_axis(arr.shape, t) is None:
            out.append((key[0], cls, None))
            continue
        out.append((key[0], cls, bits_equal(arr, joined)))
    return out


def instrument(lm, log: list, state: dict):
    """Class-swap every leaf module so its call records (name, class, output, T); the object stays what it was."""
    names = {id(m): n for n, m in lm.named_modules()}
    for _, m in lm.named_modules():
        if any(True for _ in m.children()):
            continue
        base = type(m)

        def make(base):
            def __call__(self, *a, **kw):
                out = base.__call__(self, *a, **kw)
                arr = first_array(out)
                if state["on"] and arr is not None:
                    log.append(
                        (names.get(id(self), "?"), base.__name__, arr, state["t"])
                    )
                return out

            return __call__

        m.__class__ = type(base.__name__, (base,), {"__call__": make(base)})


def prefill(lm, ids, spans, log, state):
    import contextlib

    import mlx.core as mx
    from mlx_vlm.models.cache import make_prompt_cache

    from yunshu_engine.kernels import gdn_prefill

    # a family that installed split-invariant prefill runs its prompt spans inside the prefill scope (round_driver/generic.py)
    scope = (
        gdn_prefill.prefill_scope
        if getattr(lm, "_yunshu_split_generic", None)
        else contextlib.nullcontext
    )
    cache = make_prompt_cache(lm)
    per_span, at = [], 0
    for end in spans:
        state["t"] = end - at
        log.clear()
        with scope():
            out = lm(ids[:, at:end], cache=cache)
            mx.eval(out.logits if hasattr(out, "logits") else out)
        mx.eval([a for _, _, a, _ in log])
        per_span.append(list(log))
        at = end
    log.clear()
    return per_span


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--cuts", default="64,100,205")
    ap.add_argument("--json")
    ap.add_argument(
        "--routed-split",
        action="store_true",
        help="engage the routed-expert split prefill in this process (off by default: SCOPE P-2.1-glm5-burst)",
    )
    a = ap.parse_args()
    import mlx.core as mx

    from yunshu_engine import settings
    from yunshu_engine.engine import Engine as VLMEngine

    settings.set_override("YUNSHU_SPLIT_ROUTED", bool(a.routed_split))

    engine = VLMEngine(a.model)
    engine.load()
    lm = engine._model.language_model
    print(
        "split generic installed: " + str(getattr(lm, "_yunshu_split_generic", None)),
        flush=True,
    )
    log: list = []
    state = {"on": True, "t": 0}
    instrument(lm, log, state)
    ids = mx.arange(1, a.n + 1, dtype=mx.int32)[None] % 997 + 3
    cold = prefill(lm, ids, [a.n], log, state)
    again = prefill(lm, ids, [a.n], log, state)
    control = compare(cold, again)
    noisy = [n for n, _, eq in control if eq is False]
    if not cold[0]:
        print("FAIL: no leaf module call was recorded", flush=True)
        return 2
    print(
        f"calls {len(cold[0])}; control cold==cold: "
        + ("bit-equal" if not noisy else f"DIFFERS at {noisy[:5]} (run-to-run noise)"),
        flush=True,
    )
    table: dict[str, list] = defaultdict(lambda: [0, 0, 0, None])
    result = {}
    for k in map(int, a.cuts.split(",")):
        if not 0 < k < a.n:
            continue
        rows = compare(cold, prefill(lm, ids, [k, a.n], log, state))
        first = next((n for n, _, eq in rows if eq is False), None)
        for name, cls, eq in rows:
            r = table[cls]
            r[0] += 1
            if eq is False:
                r[1] += 1
                r[3] = r[3] or f"cut {k} {name}"
            elif eq is None:
                r[2] += 1
        result[k] = first
        print(f"cut {k}: first differing module {first}", flush=True)
    print(f"{'class':36s} calls  differ  not-compared  first differing")
    for cls, (calls, diff, skip, first) in sorted(table.items()):
        print(
            f"OP {cls:33s} {calls:5d} {diff:7d} {skip:13d}  {first or ''}", flush=True
        )
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"cuts": result, "ops": table, "noise": noisy}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
