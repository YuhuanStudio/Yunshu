"""Which Flash-Next layer kind breaks split invariance? One prompt prefilled as [0, N) in one piece against [0, k) + [k, N) on
the same tiny random model (GDN layer, QSA layer, MoE, hyper connections, PLE), compared sub-module by sub-module on the
rows k..N, then the final caches. Reports max |difference| and bit equality per module; the first module that differs names
the layer kind (the sub-module list is the decoder layer's: ple, attn hyper connection, linear_attn / self_attn, mlp hyper
connection, mlp).

    python scripts/research/fn_split_bisect.py [--device cpu|gpu] [--n 80] [--chunk 8] [--cuts 5,8,13,42,64]

Needs no checkpoint (the tiny fixture of tests/unit/test_round_driver_flashnext.py). The CPU run goes to the helper Mac
through scripts/dev/m3run; --device gpu runs the Metal kernels and goes through gpuq on the M5.
"""

from __future__ import annotations

from yunshu_engine.round_driver.layer import REGISTRY
import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "python"), str(Path(__file__).resolve().parent)]

import fn_split_ops as ops  # noqa: E402


def hook(module, name, log, ctl):
    """Record one sub-module's output in ``log`` without wrapping it: the module's class becomes a subclass whose ``__call__``
    records, so the object (and every kernel plan, ``isinstance`` check and attribute the served path reads from it) stays what it
    was. A wrapper object broke the hyper-connection kernel plan (``tf_hc_plan``: no ``hc_count`` on the wrapper), which then fell back
    to the upstream path and measured a different arithmetic than the one served.

    ``ctl`` is the isolation control shared by every hook: with ``ctl["record"]`` a dict, the module's input rows are kept per span;
    with ``ctl["feed"]`` a dict of whole-prompt inputs, the module is called on the cold run's input rows of this span
    (``ctl["start"]``) instead of what the layers before it produced. A module then differs only by its own arithmetic, not because
    an earlier module (the GDN, the QSA) already differed."""
    cls = type(module)

    def call(self, *a, **k):
        x = a[0] if a else None
        if isinstance(x, mx.array) and x.ndim >= 2 and x.shape[0] == 1:
            feed = ctl.get("feed")
            if feed is not None and name in feed:
                at = ctl["start"]
                a = (feed[name][:, at : at + x.shape[1]], *a[1:])
            if ctl.get("record") is not None:
                ctl["record"].setdefault(name, []).append(x)
        out = cls.__call__(self, *a, **k)
        log.append((name, out))
        return out

    module.__class__ = type(cls.__name__, (cls,), {"__call__": call})


def instrument(lm, log, ctl):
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
                hook(getattr(layer, name), f"L{i}.{name}", log, ctl)


def block_skipped(lm, block=64):
    """Class-swap every stock QuantizedLinear of the decoder layers (not the lane ones) to a variant that, inside
    split prefill math and above ``block`` rows, calls the stock matmul on ``block``-row slices and joins them."""
    import mlx.nn as nn

    from yunshu_engine.kernels import gdn_prefill

    class Blocked(nn.QuantizedLinear):
        def __call__(self, x):
            if (
                gdn_prefill.split_enabled()
                and gdn_prefill.in_prefill()
                and x.ndim >= 2
                and x.shape[-2] > block
            ):
                rows = x.shape[-2]
                parts = [
                    nn.QuantizedLinear.__call__(self, x[..., lo : lo + block, :])
                    for lo in range(0, rows, block)
                ]
                return mx.concatenate(parts, axis=-2)
            return nn.QuantizedLinear.__call__(self, x)

    n = 0
    for layer in lm.model.layers:
        for _, module in layer.named_modules():
            if type(module) is nn.QuantizedLinear:
                module.__class__ = Blocked
                n += 1
    return n


def _scope(rows):
    """The span's split-invariant prefill scope (a no-op unless split mode is engaged, e.g. with --serving)."""
    from yunshu_engine.arch.qwen4 import flashnext

    return flashnext._span_scope(rows)


def prefill(lm, ids, spans, log, ctl):
    cache = lm.make_cache()
    out = []
    start = 0
    for end in spans:
        ctl["start"] = start
        inputs = mx.array(ids[start:end], dtype=mx.int32)[None]
        with _scope(end - start):
            h = lm(
                inputs, cache=cache, return_hidden=True, skip_logits=True
            ).hidden_states[0][0]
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


def schedule(driver, n, ckpts):
    """The span ends the round driver's own scheduler cuts a prompt of n tokens into with these checkpoints."""
    from types import SimpleNamespace

    row = SimpleNamespace(req=SimpleNamespace(ids=list(range(n))), ckpts=list(ckpts))
    ends, at = [], 0
    while at < n:
        at = driver.layer.span_end(row, at, 10**6, atom=driver.atom)
        ends.append(at)
    return ends


def whole(out, name):
    """Every span's rows of one module, joined over the sequence axis."""
    return mx.concatenate(
        [rows(o, 0, e - s) for s, e, log in out for n, o in log if n == name], axis=0
    )


def load_served(path):
    """The language model of a checkpoint loaded the way the server loads it (kernels installed, quantization as shipped)."""
    import asyncio

    from yunshu_engine import settings
    from yunshu_engine.types import EngineConfig
    from yunshu_engine.engine import Engine

    settings.set_override("YUNSHU_APC_MEMORY_GB", 1.0)
    engine = Engine(str(path), EngineConfig(prefill_step_size=2048))
    asyncio.run(engine.start())
    return engine._model.language_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument(
        "--chunk",
        type=int,
        default=8,
        help="the driver's atom grid (the tiny fixture uses 8, the engine 2048)",
    )
    ap.add_argument("--json", help="write the per-op summary here")
    ap.add_argument(
        "--isolate",
        action="store_true",
        help="feed every module the cold run's own input rows, so a module differs only by its own arithmetic (without it a "
        "differing GDN makes every later module differ too and only the first differing module is informative)",
    )
    ap.add_argument(
        "--model",
        help="a checkpoint directory (e.g. the quantized tiny Flash-Next, tiny://flashnext): loaded through the engine, so the served kernels "
        "and the real quantization (row-count dependent stock matmuls, expert GEMMs) are exercised; default: the unquantized test fixture",
    )
    ap.add_argument(
        "--cuts",
        default="5,8,13,16,21,42,64",
        help="restore / checkpoint points: the continuation after each is scheduled by the driver (a cut off the grid shifts every later span)",
    )
    ap.add_argument(
        "--serving",
        action="store_true",
        help="configure the model as the lane serving path does (lane projections, NAX prefill, chunked GDN, the split "
        "hooks) and run each span in its prefill scope",
    )
    ap.add_argument(
        "--lane",
        action="store_true",
        help="with --serving: also convert the dense projections to lane linears (YUNSHU_QWEN4_LANE; off by default)",
    )
    ap.add_argument(
        "--aligned",
        action="store_true",
        help="schedule spans with the aligned plan (atoms merge into runs up to a checkpoint or the 64-aligned tail)",
    )
    ap.add_argument(
        "--blocked-skip",
        action="store_true",
        help="research: run the stock quantized projections the lane conversion skips (hyper-connection mixes, shared "
        "experts, PLE) in 64-row blocks inside prefill math, so a row's bits cannot depend on the run length",
    )
    a = ap.parse_args()
    mx.set_default_device(mx.cpu if a.device == "cpu" else mx.gpu)
    from types import SimpleNamespace

    from tests.unit.test_round_driver_flashnext import make_tiny

    from yunshu_engine.round_driver.driver import RoundDriver

    if a.model:
        lm = load_served(a.model)
    else:
        lm, _ = make_tiny()
    if a.serving:
        from yunshu_engine.arch.qwen4.hooks import Qwen4Hooks
        from yunshu_engine.arch.qwen4.mtp import lane_projections

        report = lane_projections(lm, head=False) if a.lane else {}
        report["split_prefill"] = Qwen4Hooks().install_split_prefill(lm)
        print(f"serving kernels: {report}", flush=True)
    if a.blocked_skip:
        print(f"blocked modules: {block_skipped(lm)}", flush=True)
    driver = RoundDriver(
        SimpleNamespace(language_model=lm),
        layer=REGISTRY.select(SimpleNamespace(language_model=lm)),
        chunk=a.chunk,
        plain_verify=True,
    )
    if a.aligned:
        driver.layer.aligned_spans = True
        print("aligned span plan", flush=True)
    ids = [1 + (5 * i) % 60 for i in range(a.n)]
    log: list = []
    ctl: dict = {"record": {} if a.isolate else None, "feed": None}
    instrument(lm, log, ctl)
    cold_spans = schedule(driver, a.n, [])
    cache1, one = prefill(lm, ids, cold_spans, log, ctl)
    print(f"cold spans {cold_spans}", flush=True)
    if a.serving:
        from yunshu_engine.kernels import nax_gather

        banks = sum(
            type(m).__name__.startswith("NaxGather") for _, m in lm.named_modules()
        )
        print(
            f"expert banks swapped {banks}; nax_gather calls after cold {nax_gather.CALLS}",
            flush=True,
        )
    missing = ops.missing_ops([n for n, _ in one[0][2]])
    if missing:
        print(
            f"NOT HOOKED: no module of {missing} was called through __call__ on the served path; the probe cannot see them",
            flush=True,
        )
        sys.exit(2)
    if a.isolate:
        # every cut run now feeds each module the cold run's input rows: a module differs only by its own arithmetic
        ctl["feed"] = {n: mx.concatenate(v, axis=1) for n, v in ctl["record"].items()}
        ctl["record"] = None
        print(
            f"isolated: {len(ctl['feed'])} modules fed the cold run's inputs",
            flush=True,
        )
    worst = {}
    # control: the cold run again. A difference here is run-to-run noise of the device, not an effect of any cut
    cache0, again = prefill(lm, ids, cold_spans, log, ctl)
    for name in [n for n, _ in one[0][2]]:
        d = mx.abs(whole(one, name) - whole(again, name))
        mx.eval(d)
        worst[f"control.{name}"] = float(d.max())
    for (n1, s1), (_, s2) in zip(
        state_arrays(cache1), state_arrays(cache0), strict=True
    ):
        d = mx.abs(s1.astype(mx.float32) - s2.astype(mx.float32))
        mx.eval(d)
        worst[f"control.{n1}"] = float(d.max())
    noisy = {n: m for n, m in worst.items() if m > 0}
    print(
        "CONTROL",
        "cold == cold, bit-equal"
        if not noisy
        else f"cold vs cold DIFFERS (run-to-run noise): {noisy}",
        flush=True,
    )
    for k in map(int, a.cuts.split(",")):
        if not 0 < k < a.n:
            continue
        spans = schedule(driver, a.n, [k])
        cache2, two = prefill(lm, ids, spans, log, ctl)
        on_grid = k % a.chunk == 0
        print(
            f"cut {k} ({'on' if on_grid else 'off'} the grid {a.chunk}): spans {spans}",
            flush=True,
        )
        first = None
        for name in [n for n, _ in one[0][2]]:
            a_rows, b_rows = whole(one, name), whole(two, name)
            if a_rows.shape != b_rows.shape:
                # a span did not go through this module's __call__ (a 1-token span takes the decode forward): that is a different
                # path, not a rounding difference, and it cannot be compared row by row
                worst[name] = float("inf")
                first = first or name
                print(
                    f"  {name:<28} PATH DIFFERS: rows {tuple(a_rows.shape)} vs {tuple(b_rows.shape)} (a span ran outside the module)",
                    flush=True,
                )
                continue
            d = mx.abs(a_rows - b_rows)
            mx.eval(d)
            m, eq = float(d.max()), bool(mx.all(d == 0))
            worst[name] = max(worst.get(name, 0.0), m)
            first = first or (None if eq else name)
            print(
                f"  {name:<28} max|d| {m:.3e}  {'bit-equal' if eq else 'DIFFERS'}",
                flush=True,
            )
        for (n1, s1), (_, s2) in zip(
            state_arrays(cache1), state_arrays(cache2), strict=True
        ):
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
    summary = ops.by_op(worst)
    for line in ops.report(summary):
        print("OP", line, flush=True)
    if a.json:
        Path(a.json).write_text(
            json.dumps({"device": a.device, "cuts": a.cuts, "ops": summary}, indent=1)
        )
    if not ops.passed(summary):
        sys.exit(1)


if __name__ == "__main__":
    main()
