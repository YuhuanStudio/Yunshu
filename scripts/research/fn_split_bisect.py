"""Which Flash-Next layer kind breaks split invariance? One prompt prefilled as [0, N) in one piece against [0, k) + [k, N) on
the same tiny random model (GDN layer, QSA layer, MoE, hyper connections, PLE), compared sub-module by sub-module on the
rows k..N, then the final caches. Reports max |difference| and bit equality per module; the first module that differs names
the layer kind (the sub-module list is the decoder layer's: ple, attn hyper connection, linear_attn / self_attn, mlp hyper
connection, mlp).

    python scripts/research/fn_split_bisect.py [--device cpu|gpu] [--n 48] [--splits 8,13,21,42]

Needs no checkpoint (the tiny fixture of tests/unit/test_round_driver_flashnext.py). The CPU run goes to the helper Mac
through scripts/dev/m3run; --device gpu runs the Metal kernels and goes through gpuq on the M5.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "python")]


class Rec(nn.Module):
    """Wraps one sub-module and appends its output (cast to float32) to a shared log."""

    def __init__(self, inner, name, log):
        super().__init__()
        self.inner, self._name, self._log = inner, name, log

    def __call__(self, *a, **k):
        out = self.inner(*a, **k)
        self._log.append((self._name, out))
        return out


def instrument(lm, log):
    for i, layer in enumerate(lm.model.layers):
        for name in (
            "ple",
            "attn_hyper_connection",
            "linear_attn",
            "self_attn",
            "mlp_hyper_connection",
            "mlp",
        ):
            if name in layer:
                setattr(layer, name, Rec(getattr(layer, name), f"L{i}.{name}", log))


def prefill(lm, ids, spans, log):
    cache = lm.make_cache()
    out = []
    start = 0
    for end in spans:
        inputs = mx.array(ids[start:end], dtype=mx.int32)[None]
        h = lm(inputs, cache=cache, return_hidden=True, skip_logits=True).hidden_states[
            0
        ][0]
        mx.eval(h)
        out.append((start, end, [(n, o) for n, o in log]))
        log.clear()
        start = end
    return cache, out


def rows(x, lo, hi):
    """x [1, T, ...] or a tuple of them: the rows lo..hi of the sequence axis, float32."""
    if isinstance(x, (tuple, list)):
        x = x[0]
    return x[0, lo:hi].astype(mx.float32)


def state_arrays(cache):
    out = []
    for i, c in enumerate(cache):
        for j, a in enumerate(getattr(c, "state", None) or []):
            if isinstance(a, mx.array):
                out.append((f"cache{i}.{type(c).__name__}.state{j}", a))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--splits", default="4,8,13,21,32")
    a = ap.parse_args()
    mx.set_default_device(mx.cpu if a.device == "cpu" else mx.gpu)
    from tests.unit.test_round_driver_flashnext import make_tiny

    lm, _ = make_tiny()
    ids = [1 + (5 * i) % 60 for i in range(a.n)]
    log_one: list = []
    instrument(lm, log_one)
    # the reference: one piece
    cache1, one = prefill(lm, ids, [a.n], log_one)
    names = [n for n, _ in one[0][2]]
    worst = {}
    for k in map(int, a.splits.split(",")):
        if not 0 < k < a.n:
            continue
        cache2, two = prefill(lm, ids, [k, a.n], log_one)
        print(f"split [0,{k}) + [{k},{a.n}):", flush=True)
        first = None
        for (n1, o1), (n2, o2) in zip(one[0][2], two[1][2], strict=True):
            assert n1 == n2
            d = mx.abs(rows(o1, k, a.n) - rows(o2, 0, a.n - k))
            mx.eval(d)
            m, eq = float(d.max()), bool(mx.all(d == 0))
            worst[n1] = max(worst.get(n1, 0.0), m)
            first = first or (None if eq else n1)
            print(
                f"  {n1:<28} max|d| {m:.3e}  {'bit-equal' if eq else 'DIFFERS'}",
                flush=True,
            )
        for (n1, s1), (n2, s2) in zip(
            state_arrays(cache1), state_arrays(cache2), strict=True
        ):
            if s1.shape != s2.shape:
                print(f"  {n1:<28} shape {s1.shape} vs {s2.shape}", flush=True)
                continue
            d = mx.abs(s1.astype(mx.float32) - s2.astype(mx.float32))
            mx.eval(d)
            worst[n1] = max(worst.get(n1, 0.0), float(d.max()))
            print(
                f"  {n1:<28} max|d| {float(d.max()):.3e}  {'bit-equal' if bool(mx.all(d == 0)) else 'DIFFERS'}",
                flush=True,
            )
        print(f"  first differing module: {first}", flush=True)
    bad = {n: m for n, m in worst.items() if m > 0}
    print("SUMMARY", "all bit-equal" if not bad else f"differs: {bad}", flush=True)


if __name__ == "__main__":
    main()
