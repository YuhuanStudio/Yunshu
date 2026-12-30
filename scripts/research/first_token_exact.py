"""B-575: one short tool prompt whose first answer token swings with the way the prompt was computed. What is right, and which operation moves it?

    first_token_exact.py ways   --model DIR --out DIR     exact float32 against bf16, by class of operation, alone and in pairs, and what it costs (stock kernels)
    first_token_exact.py whole  --model DIR --out DIR     the whole prompt in fp32: what may be stored in bf16, whether its end is enough, the time (whole-tf32: after it)
    first_token_exact.py sample --model DIR --out DIR     sampled answers from the exact and from the bf16 states
    first_token_exact.py suite  --model DIR --out DIR     160 tool prompts (tool_prompts.py), exact and stock bf16
    first_token_exact.py served-suite --model DIR --tree DIR --out DIR     the same prompts on a real server of TREE, cold and restored
    first_token_exact.py served --model DIR --tree DIR --out DIR     a real server of TREE: cold, restored at 128 from its own and from other requests' checkpoints
    first_token_exact.py read   --out DIR                 the tables (numpy only)

``served`` also writes every checkpoint of 128 tokens the server stored (``ckpt-<case>-<n>.npz``), so that two of them can be compared array by array."""

from __future__ import annotations

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)

import argparse
import json
import math
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if (
    "serve-with-dumps" not in sys.argv[1:2]
):  # that process runs the engine of the tree it was given (PYTHONPATH)
    sys.path[:0] = [
        str(ROOT / "scripts"),
        str(ROOT / "python"),
        str(Path(__file__).parent),
    ]

QUESTION = "台北現在天氣如何？"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather of a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
CUT = 128


def arrays_of(cache) -> dict:
    """name -> array of every array a list of layer caches holds."""
    import mlx.core as mx

    out = {}

    def walk(name, v):
        if isinstance(v, mx.array):
            out[name] = v
        elif isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                walk(f"{name}.{i}", x)
        elif isinstance(v, dict):
            for k, x in v.items():
                walk(f"{name}.{k}", x)
        elif hasattr(v, "__dict__") and "cache" in type(v).__name__.lower():
            for k, x in vars(v).items():
                walk(f"{name}.{k}", x)

    for i, c in enumerate(cache):
        for k, v in vars(c).items():
            walk(f"{i:02d}.{type(c).__name__}.{k}", v)
    return out


def save_state(path: Path, cache, length: int) -> None:
    import mlx.core as mx
    import numpy as np

    got, kinds = {}, set()
    for name, a in arrays_of(cache).items():
        kinds.add(f"{name.split('.', 1)[1]} {a.dtype}")
        if (
            a.ndim >= 3
            and name.split(".")[2] in ("keys", "values")
            and a.shape[2] >= length
        ):
            a = a[:, :, :length]
        got[name] = a.astype(mx.float32) if mx.issubdtype(a.dtype, mx.floating) else a
    mx.eval(got)
    print(f"stored as {sorted(kinds)}", flush=True)
    np.savez(path, **{k: np.array(v) for k, v in got.items()})


# ---- exact float32 against bf16, by class of operation -------------------------------------------------------------------------------

GOOD = (
    "I",
    "<tool_call>",
    "Let",
    "让我",
)  # first tokens said to lead to a call; ``sample`` tests that
PATTERNS = (  # every way is one draw of the rounding: exact float32 gives the same for all of them
    (),
    (128,),
    (64,),
    (64, 128),
    (32,),
    (96,),
    (160,),
    (32, 64, 96, 128, 160),
)


def arms() -> dict:
    """name -> (classes in bf16, first exact layer, exact for the last span only)."""
    import itertools

    from mixed_precision import ALL, CLASSES

    out = {"exact": (frozenset(), None, False), "all bf16": (ALL, None, False)}
    for k in CLASSES:
        out[f"exact: {k}"] = (ALL - {k}, None, False)
    for a, b in itertools.combinations(CLASSES, 2):
        out[f"exact: {a} + {b}"] = (ALL - {a, b}, None, False)
    for k in CLASSES:
        out[f"bf16: {k}"] = (frozenset({k}), None, False)
    for n in (10, 20, 30):
        out[f"exact: layers from {n}"] = (ALL, n, False)
    out["exact: the last span"] = (ALL, None, True)
    out["exact: experts + attention, the last span"] = (
        ALL - {"experts", "attention"},
        None,
        True,
    )
    return out


def run_arm(m, arm, ids, cuts):
    low, exact_from, last_only = arm
    bf, fp = m.mx.bfloat16, m.mx.float32
    if not last_only:
        m.set(low, exact_from)
        return m.prompt(ids, cuts)

    from mixed_precision import ALL

    def turn(cache, k, of):
        last = k + 1 == of
        m.set(low if last and low != ALL else () if last else ALL)
        m.cast(cache, fp if last else bf)

    return m.prompt(ids, cuts, turn)


def one_cut(ids) -> tuple:
    return (128,) if len(ids) > 136 else (64,)


def ways(model: str, out: Path) -> int:
    """How far every arm is from exact: on the prompt of B-575 (8 ways) and on 40 short tool prompts (2 ways); then what the arms cost."""
    import time

    import numpy as np
    from mixed_precision import Mixed
    from tool_prompts import prompts

    m = Mixed(model)
    mx = m.mx
    ids = m.ids(TOOLS, QUESTION)
    good = [int(m.tok.encode(t, add_special_tokens=False)[0]) for t in GOOD]
    call = good[1]
    suite = [
        m.ids(p["tools"], p["question"]) for p in prompts() if p["size"] == "short"
    ]
    suite = suite[::2]
    table: list = []
    truth: list = []
    for name, arm in arms().items():
        t0 = time.time()
        mass, p_call, kl, tops = [], [], [], []
        for cuts in PATTERNS:
            if arm[2] and not cuts:
                continue
            lp = np.array(run_arm(m, arm, ids, cuts)[0])[0]
            if name == "exact" and not cuts:
                base = lp
            p = np.exp(lp)
            mass.append(float(p[good].sum()))
            p_call.append(float(p[call]))
            kl.append(float((np.exp(base) * (base - lp)).sum()))
            tops.append(
                [
                    (m.tok.decode([int(t)]), round(float(p[t]), 3))
                    for t in np.argsort(-lp)[:5]
                ]
            )
        far = []
        for i, q in enumerate(suite):
            for cuts in ((), one_cut(q)):
                if arm[2] and not cuts:
                    continue
                lp = np.array(run_arm(m, arm, q, cuts)[0])[0]
                if name == "exact" and not cuts:
                    truth.append(lp)
                far.append(float((np.exp(truth[i]) * (truth[i] - lp)).sum()))
        row = dict(
            name=name,
            mass=mass,
            p_call=p_call,
            kl=kl,
            suite_kl=far,
            top=tops,
            seconds=round(time.time() - t0, 1),
        )
        table.append(row)
        print(
            f"{name:44} mass {np.mean(mass):.3f} ({min(mass):.3f} to {max(mass):.3f})  call {np.mean(p_call):.3f}  KL {np.mean(kl):.3f}  | 40 prompts: KL mean {np.mean(far):.4f} median {np.median(far):.4f}",
            flush=True,
        )
        (out / "ways.json").write_text(json.dumps(table, ensure_ascii=False))
    # cost in this harness (stock kernels, one row): an estimate of the order of size, not of the engine
    long = (suite[0] * 12)[:1024]
    cost = {}
    for name, arm in arms().items():
        if "+" in name or name.startswith("bf16:") or arm[2]:
            continue
        times = []
        for _ in range(3):
            t0 = time.time()
            _, cache = run_arm(m, arm, long, ())
            times.append(time.time() - t0)
        token = mx.array([[call]])
        t0 = time.time()
        for _ in range(32):
            mx.eval(m.logprobs(m.lm(token, cache=cache)))
        cost[name] = dict(
            prefill_1024_s=round(min(times), 3),
            step_ms=round((time.time() - t0) / 32 * 1e3, 1),
        )
        print(name, cost[name], flush=True)
    from mlx.utils import tree_flatten

    for (cls, _), spots in m.places.items():
        for _, _, exact, low, _ in spots:
            a = sum(v.nbytes for _, v in tree_flatten(exact.parameters()))
            b = sum(
                v.nbytes
                for _, v in tree_flatten(
                    object.__getattribute__(low, "inner").parameters()
                )
            )
            here = cost.setdefault(f"bytes {cls}", [0, 0])
            here[0] += b
            here[1] += a
    print({k: v for k, v in cost.items() if k.startswith("bytes")}, flush=True)
    (out / "ways_cost.json").write_text(json.dumps(cost, indent=1))
    print(f"peak {m.mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
    print("DONE", flush=True)
    return 0


# ---- the price of the whole prompt in fp32 ---------------------------------------------------------------------------------------------


def whole(
    model: str, out: Path, tf32: bool, parts: bool = False, wide: bool = False
) -> int:
    """The prompt in fp32 over the quantized weights: which state may be stored in bf16, whether the end alone is enough, and the time.

    ``tf32``: float32 matmuls on the tensor units in their reduced precision (MLX's default). Every arm is compared with exact float32 (written by
    the run without ``tf32``): the prompt of B-575 in 8 ways and 80 other tool prompts, each with a checkpoint in the middle."""
    import time

    import numpy as np
    from mixed_precision import ALL, Mixed
    from tool_prompts import prompts

    m = Mixed(model, tf32=tf32)
    mx = m.mx
    bf, fp = mx.bfloat16, mx.float32
    a, b = mx.random.normal((512, 512)), mx.random.normal((512, 512))
    far = np.linalg.norm(
        np.array(a @ b) - np.array(a).astype(np.float64) @ np.array(b)
    ) / np.linalg.norm(np.array(a @ b))
    print(f"float32 matmul: relative error {far:.1e} (tf32 asked: {tf32})", flush=True)
    if (far > 1e-5) != tf32:
        return 1
    ids = m.ids(TOOLS, QUESTION)
    good = [int(m.tok.encode(t, add_special_tokens=False)[0]) for t in GOOD]
    suite = [
        (p["id"], m.ids(p["tools"], p["question"]))
        for p in [*prompts()[:80:2], *prompts()[80::2]]
    ]
    sizes = sorted(len(q) for _, q in suite)
    print(f"{len(suite)} prompts of {sizes[0]} to {sizes[-1]} tokens", flush=True)

    def kv(cache, dtype):
        m.cast([c for c in cache if hasattr(c, "keys")], dtype)

    def recurrent(cache, dtype):
        m.cast([c for c in cache if not hasattr(c, "keys")], dtype)

    def convolution(cache, dtype):
        """Only the last inputs of the GDN's convolution: the engine keeps the recurrence itself in fp32."""
        for c in cache:
            if not hasattr(c, "keys") and c.cache[0] is not None:
                c.cache = [m.to(c.cache[0], dtype), *c.cache[1:]]

    def fp32(store=(), plain=True):
        """The prompt in fp32; the state a checkpoint keeps goes through bf16 where ``store`` says so."""

        def go(q, cuts):
            m.set((), plain=("gdn",) if plain else ())

            def turn(cache, k, of):
                if "kv" in store:
                    kv(cache, bf)
                if "recurrent" in store:
                    recurrent(cache, bf)
                if "convolution" in store:
                    convolution(cache, bf)
                m.cast(cache, fp)

            return m.prompt(q, cuts, turn)

        return go

    def low(q, cuts):
        m.set(ALL)
        return m.prompt(q, cuts)

    def tail(n, first_low=True):
        """bf16 up to the last ``n`` tokens, fp32 for them (or the other way round)."""

        def go(q, cuts):
            at = max(0, len(q) - n)
            if at:
                cuts = (*(c for c in cuts if c < at), at)

            def turn(cache, k, of):
                end = k + 1 == of
                if end == first_low:
                    m.set((), plain=("gdn",))
                    m.cast(cache, fp)
                else:
                    m.set(ALL)
                    m.cast(cache, bf)

            return m.prompt(q, cuts, turn)

        return go

    arms = {
        "exact": fp32(plain=False),
        "bf16": low,
        "fp32, MLX's own GDN": fp32(),
        "the same, K/V stored in bf16": fp32(("kv",)),
        "the same, GDN state stored in bf16": fp32(("recurrent",)),
        "the same, both stored in bf16": fp32(("kv", "recurrent")),
        "the same, K/V and convolution in bf16": fp32(("kv", "convolution")),
        "bf16, last 32 in fp32": tail(32),
        "bf16, last 64 in fp32": tail(64),
        "bf16, last 256 in fp32": tail(256),
        "bf16, last 1024 in fp32": tail(1024),
        "fp32, last 42 in bf16": tail(42, first_low=False),
    }
    if tf32:
        arms = {
            k: v
            for k, v in arms.items()
            if k == "bf16" or k.startswith(("fp32, MLX", "the same"))
        }
    kinds = ("gdn", "attention", "hyper", "ple", "router", "experts", "residual")
    but = {
        f"fp32 but {' + '.join(b)}": b
        for b in [
            *((k,) for k in kinds),
            ("experts", "ple"),
            ("experts", "ple", "attention"),
        ]
    }
    # the cheap alternative: bf16 but these
    for some in (
        ("gdn", "hyper"),
        ("gdn", "hyper", "residual"),
        ("gdn", "hyper", "residual", "ple"),
        ("hyper", "residual"),
    ):
        but[f"bf16 but {' + '.join(some)}"] = tuple(sorted(ALL - set(some)))

    def without(classes):
        """fp32 with these classes left in bf16: what need not be rewritten, and what the class costs."""

        def go(q, cuts):
            m.set(classes, plain=("gdn",) if "gdn" not in classes else ())

            def turn(cache, k, of):
                kv(cache, bf)
                m.cast(cache, fp)
                if "attention" in classes:
                    kv(cache, bf)
                if "gdn" in classes:
                    convolution(cache, bf)

            return m.prompt(q, cuts, turn)

        return go

    if parts:
        arms = {k: without(b) for k, b in but.items()}
    if wide:

        def widened(mode, classes=()):
            """fp32 between the matmuls, bf16 into them, their sums not rounded; K/V and convolution stored in bf16."""
            inner = without(classes)

            def go(q, cuts):
                m.wide_matmuls(mode)
                try:
                    return inner(q, cuts)
                finally:
                    m.wide_matmuls(None)

            return go

        arms = {
            "bf16": low,
            "bf16 but router": without(tuple(sorted(ALL - {"router"}))),
            "bf16 but router + residual": without(
                tuple(sorted(ALL - {"router", "residual"}))
            ),
            "fp32, K/V stored in bf16": fp32(("kv",)),
            "bf16 into the matmuls, fp32 out": widened("rounded"),
            "the same, attention in bf16": widened("rounded", ("attention",)),
            "the same, weights exact": widened("exact"),
        }
    label = "wide" if wide else "parts" if parts else "tf32" if tf32 else "fp32"
    keep = out / "whole-exact.npz"
    truth = dict(np.load(keep)) if tf32 or wide else {}
    table = {}
    for name, go in arms.items():
        t0 = time.time()
        mass, kl = [], {}
        for cuts in PATTERNS:
            p = np.exp(np.array(go(ids, cuts)[0])[0])
            mass.append(float(p[good].sum()))
        for pid, q in suite:
            lp = np.array(
                go(q, () if name == "exact" else (len(q) // 128 * 64 or 64,))[0]
            )[0]
            if name == "exact":
                truth[pid] = lp
            kl[pid] = float((np.exp(truth[pid]) * (truth[pid] - lp)).sum())
        table[name] = dict(mass=mass, kl=kl)
        if wide:  # a second draw of the rounding for every prompt
            table[name]["kl_whole"] = {
                pid: float(
                    (
                        np.exp(truth[pid]) * (truth[pid] - np.array(go(q, ())[0])[0])
                    ).sum()
                )
                for pid, q in suite
            }
        s, big = (
            [v for k, v in kl.items() if k.startswith(size)]
            for size in ("short", "long")
        )
        print(
            f"{name:38} mass {np.mean(mass):.3f} ({min(mass):.3f} to {max(mass):.3f})  | KL of the first token: 40 short mean {np.mean(s):.4f} median {np.median(s):.5f}, 40 long mean {np.mean(big):.4f} median {np.median(big):.5f}  ({time.time() - t0:.0f} s)",
            flush=True,
        )
        (out / f"whole-{label}.json").write_text(json.dumps(table))
    if wide:
        print(f"peak {mx.get_peak_memory() / 1e9:.1f} GB\nDONE", flush=True)
        return 0
    if not tf32:
        np.savez(keep, **truth)
    # time: whole prompts in spans of 2,048, then the short turn after a restore
    text = [t for _, q in suite for t in q]
    text = (text * (33000 // len(text) + 1))[:33000]
    ways = {"bf16": (ALL, ()), "fp32": ((), ("gdn",))}
    if parts:
        ways = {k: (b, ("gdn",) if "gdn" not in b else ()) for k, b in but.items()}
    if not tf32:
        ways["fp32, exact GDN"] = ((), ())
    cost: dict = {}
    for name, (classes, plain) in ways.items():
        m.set(classes, plain=plain)
        for n in (1024, 8192, 32768):
            if n > 8192 and name == "fp32, exact GDN":
                continue
            mx.clear_cache()
            mx.reset_peak_memory()
            before = mx.get_active_memory()
            times = []
            for _ in range(1 if n > 8192 else 3):
                t0 = time.perf_counter()
                _, cache = m.prompt(text[:n], tuple(range(2048, n, 2048)))
                times.append(time.perf_counter() - t0)
            row = {
                "s": round(min(times), 3),
                "peak over the model, GB": round(
                    (mx.get_peak_memory() - before) / 1e9, 2
                ),
            }
            for tail_n in (42, 200):
                last = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    got = m.logprobs(
                        m.lm(mx.array([text[n : n + tail_n]]), cache=cache)
                    )[:, -1]
                    mx.eval(got, [v for c in cache for v in m._arrays(c)])
                    last.append(time.perf_counter() - t0)
                row[f"{tail_n} more tokens, ms"] = round(min(last) * 1e3, 1)
            cost[f"{name}, {n}"] = row
            print(f"{name}, {n} tokens: {row}", flush=True)
    (out / f"whole-cost-{label}.json").write_text(json.dumps(cost, indent=1))
    print(f"peak {m.mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
    print("DONE", flush=True)
    return 0


def handover(model: str, out: Path, tf32: bool) -> int:
    """What the hand-over from an fp32 prompt to a bf16 decode loses, over the next ``STEPS`` tokens, and what an fp32 GDN costs in the decode.

    40 tool prompts; the tokens are the exact greedy answer, given one by one. The run without ``tf32`` writes the exact answer first."""
    import time

    import numpy as np
    from mixed_precision import ALL, Mixed
    from tool_prompts import prompts

    steps, kept = 24, 1024
    m = Mixed(model, tf32=tf32)
    mx = m.mx
    bf, fp = mx.bfloat16, mx.float32
    suite = [
        (p["id"], m.ids(p["tools"], p["question"]))
        for p in [*prompts()[:80:4], *prompts()[80::4]]
    ]
    gdn = ALL - {"gdn"}
    first = {
        "exact prompt": lambda: m.set(),
        "TF32 prompt": lambda: m.set((), plain=("gdn",)),
        "bf16 prompt": lambda: m.set(ALL),
    }
    # (classes in bf16 while decoding, GDN in fp32, arrays of the GDN state that go through bf16)
    then = {
        "decode in bf16, state all bf16": (ALL, (), (0, 1)),
        "decode in bf16, recurrence fp32 (the engine today)": (ALL, (), (0,)),
        "decode in bf16 but the GDN": (gdn, ("gdn",), ()),
    }

    def hand(cache, low, narrow):
        for c in cache:
            if hasattr(c, "keys"):
                m.cast([c], bf if low else fp)
            else:
                c.cache = [
                    m.to(v, bf if low and i in narrow else fp)
                    if i < 2 and v is not None
                    else v
                    for i, v in enumerate(c.cache)
                ]

    def follow(last, cache, tokens):
        """Log-probs before each of ``tokens`` [len, V]; the greedy answer is made when ``tokens`` is None."""
        rows, made = [last[0]], []
        for i in range(steps):
            t = (
                int(tokens[i])
                if tokens is not None
                else int(mx.argmax(rows[-1]).item())
            )
            made.append(t)
            if i + 1 < steps:
                rows.append(m.logprobs(m.lm(mx.array([[t]]), cache=cache))[0, -1])
                mx.eval(rows[-1])
        return mx.stack(rows), made

    keep = out / "handover-exact.npz"
    truth = dict(np.load(keep)) if tf32 else {}
    if not tf32:
        for pid, q in suite:
            m.set()
            lp, made = follow(*m.prompt(q), None)
            ids = mx.argpartition(-lp, kept, axis=-1)[:, :kept]
            truth[f"{pid}/ids"], truth[f"{pid}/tokens"] = np.array(ids), np.array(made)
            truth[f"{pid}/lp"] = np.array(mx.take_along_axis(lp, ids, axis=-1))
        np.savez(keep, **truth)
    table = {}
    for a, start_with in first.items():
        if a == ("exact prompt" if tf32 else "TF32 prompt"):
            continue
        for b, (low, plain, narrow) in then.items():
            per = {}
            for pid, q in suite:
                start_with()
                last, cache = m.prompt(q)
                m.set(low, plain=plain)
                hand(cache, low, narrow)
                lp, _ = follow(last, cache, truth[f"{pid}/tokens"])
                got = np.array(
                    mx.take_along_axis(lp, mx.array(truth[f"{pid}/ids"]), axis=-1)
                )
                want = truth[f"{pid}/lp"]
                p = np.exp(want)
                rest, other = 1 - p.sum(-1), np.maximum(1 - np.exp(got).sum(-1), 1e-12)
                tail = np.where(
                    rest > 1e-7, rest * np.log(np.maximum(rest, 1e-12) / other), 0
                )
                per[pid] = ((p * (want - got)).sum(-1) + tail).tolist()
            table[f"{a}, {b}"] = per
            v = np.array(list(per.values()))
            state = next(c for c in cache if not hasattr(c, "keys")).cache
            print(
                f"{a}, {b:52} KL first token {v[:, 0].mean():.4f} | second {v[:, 1].mean():.4f} | tokens 2 to {steps} mean {v[:, 1:].mean():.4f} median {np.median(v[:, 1:]):.5f} | state at the end {state[0].dtype} {state[1].dtype}",
                flush=True,
            )
            (out / f"handover-{'tf32' if tf32 else 'fp32'}.json").write_text(
                json.dumps(table)
            )
    text = (suite[-1][1] * 8)[:1024]
    for b, (low, plain, narrow) in then.items():
        times = []
        for _ in range(3):
            m.set(ALL)
            _, cache = m.prompt(text)
            m.set(low, plain=plain)
            hand(cache, low, narrow)
            token = mx.array([[text[0]]])
            t0 = time.perf_counter()
            for _ in range(64):
                mx.eval(m.lm(token, cache=cache).logits)
            times.append((time.perf_counter() - t0) / 64 * 1e3)
        print(f"{b}: {min(times):.2f} ms a token (stock kernels, one row)", flush=True)
    print(f"peak {mx.get_peak_memory() / 1e9:.1f} GB\nDONE", flush=True)
    return 0


# ---- the end result: sampled answers ---------------------------------------------------------------------------------------------------


def scored(tok, tokens: list[int], tools) -> dict:
    from tool_prompts import calls_in, well_formed

    text = tok.decode(tokens)
    return dict(
        first=tok.decode(tokens[:1]),
        n=len(tokens),
        call=well_formed(calls_in(text), tools),
        call60=well_formed(calls_in(tok.decode(tokens[:60])), tools),
        text=text,
    )


def check_batch(m, ids) -> float:
    """Largest KL between the batched single-token steps and the whole prompt at once, both exact: must be about 0."""
    import numpy as np

    m.set()
    whole = np.array(m.prompt(ids)[0])[0]
    _, cache = m.prompt(ids[:-5])
    m.spread(cache, 4)
    for t in ids[-5:]:
        got = m.lm(m.mx.array([[t]] * 4), cache=cache)
    lp = np.array(m.logprobs(got)[:, -1])
    return float((np.exp(whole) * (whole - lp)).sum(-1).max())


def show(name, rows) -> None:
    n = len(rows)
    c, c60 = (sum(r[k] is not None for r in rows) for k in ("call", "call60"))
    by: dict = {}
    for r in rows:
        by.setdefault(r["first"], [0, 0])
        by[r["first"]][0] += 1
        by[r["first"]][1] += r["call"] is not None
    print(
        f"{name:44} {n} answers: a well-formed call in {c} ({c / n:.2f}); within 60 tokens {c60}; by first token (answers, with call) {dict(sorted(by.items(), key=lambda kv: -kv[1][0]))}",
        flush=True,
    )


def sample(model: str, out: Path, n: int, tokens: int) -> int:
    """The prompt of B-575: ``n`` answers from every state, and what each kind of beginning leads to."""
    from mixed_precision import ALL, Mixed

    m = Mixed(model)
    bf, fp = m.mx.bfloat16, m.mx.float32
    ids = m.ids(TOOLS, QUESTION)
    worst = check_batch(m, ids)
    print(f"batched steps against the whole prompt, exact: KL {worst:.2e}", flush=True)
    if worst > 1e-3:
        return 1
    got = {}
    for name, first, cuts, then in (
        ("exact, exact", (), (), ()),
        ("exact, then bf16", (), (), ALL),
        ("bf16 one span, then bf16", ALL, (), ALL),
        ("bf16 one span, then exact", ALL, (), ()),
        ("bf16 cut at 128, then bf16", ALL, (128,), ALL),
        ("bf16 cut at 128, then exact", ALL, (128,), ()),
        ("bf16 cut at 64 and 128, then bf16", ALL, (64, 128), ALL),
    ):
        m.set(first)
        last, cache = m.prompt(ids, cuts)
        m.set(then)
        m.cast(cache, bf if then else fp)
        rows = [scored(m.tok, r, TOOLS) for r in m.sample(last, cache, n, tokens, 1)]
        got[name] = rows
        show(name, rows)
        (out / "sample.json").write_text(json.dumps(got, ensure_ascii=False, indent=1))
    # what every beginning leads to, exact: the token is given, the rest is sampled
    m.set()
    for word in (*GOOD, '{"', "[{", "[System", "我无法", "我不能", "目前", "The"):
        first = [int(t) for t in m.tok.encode(word, add_special_tokens=False)][:1]
        last, cache = m.prompt(ids + first)
        rows = [
            scored(m.tok, first + r, TOOLS)
            for r in m.sample(last, cache, 32, tokens, 2)
        ]
        got[f"given {word}"] = rows
        show(f"given {word}, exact", rows)
        (out / "sample.json").write_text(json.dumps(got, ensure_ascii=False, indent=1))
    print(f"peak {m.mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
    print("DONE", flush=True)
    return 0


def suite(model: str, out: Path, n: int, tokens: int) -> int:
    """All 160 tool prompts, ``n`` answers each: exact, and everything in bf16 with the stock kernels."""
    import numpy as np
    from mixed_precision import ALL, Mixed
    from tool_prompts import prompts

    m = Mixed(model)
    if (worst := check_batch(m, m.ids(TOOLS, QUESTION))) > 1e-3:
        print(f"batched steps differ from the whole prompt: {worst}")
        return 1
    call = int(m.tok.encode("<tool_call>", add_special_tokens=False)[0])
    more = bool(os.environ.get("FT_MORE"))
    for label, low in (
        (("exact-more", ()),) if more else (("exact", ()), ("stock-bf16", ALL))
    ):
        m.set(low)
        rows = []
        for i, p in enumerate(prompts(more)):
            ids = m.ids(p["tools"], p["question"])
            last, cache = m.prompt(ids)
            lp = np.array(last)[0]
            best = np.argsort(-lp)[:40]
            answers = [
                scored(m.tok, r, p["tools"])
                for r in m.sample(last, cache, n, tokens, i)
            ]
            rows.append(
                dict(
                    id=p["id"],
                    expect=p["expect"],
                    tokens=len(ids),
                    p_call=float(np.exp(lp[call])),
                    top=[(m.tok.decode([int(t)]), float(lp[t])) for t in best],
                    answers=answers,
                )
            )
            (out / f"suite-{label}.json").write_text(
                json.dumps(rows, ensure_ascii=False)
            )
        print(label, verdict(rows), flush=True)
    print(f"peak {m.mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
    print("DONE", flush=True)
    return 0


def verdict(rows) -> dict:
    """Share of answers that do the right thing: the right tool where one is needed, no call where none is."""
    out = {}
    for size in ("short", "long"):
        for kind in ("call", "plain"):
            pick = [
                r
                for r in rows
                if r["id"].startswith(size)
                and (r["expect"] is not None) == (kind == "call")
            ]
            good = [a["call"] == r["expect"] for r in pick for a in r["answers"]]
            out[f"{size} {kind}"] = f"{sum(good)}/{len(good)}"
    return out


# ---- a real server -------------------------------------------------------------------------------------------------------------------


def serve_with_dumps(args: list[str]) -> int:
    """The server process: every stored checkpoint of ``CUT`` tokens is also written to ``FT_OUT``."""
    _hermetic.scrub(in_place=True)
    from yunshu_engine import apc_manager

    out = Path(os.environ["FT_OUT"])
    original = apc_manager.YunshuAPCManager.store_exact_cache
    n = [0]

    def store(self, token_ids, prompt_cache, **kw):
        if len(token_ids) == CUT:
            n[0] += 1
            save_state(
                out / f"ckpt-{os.environ['FT_CASE']}-{n[0]}.npz", prompt_cache, CUT
            )
        return original(self, token_ids, prompt_cache, **kw)

    apc_manager.YunshuAPCManager.store_exact_cache = store
    from yunshu_cli import main as cli

    sys.argv = [sys.argv[0], *args]
    cli()
    return 0


def ask(
    url: str,
    model: str,
    question: str,
    *,
    thinking=False,
    headers=None,
    tokens=1,
    tools=TOOLS,
    seed=None,
    system=None,
    more=None,
) -> dict:
    body = dict(
        model=model,
        max_tokens=tokens,
        temperature=0,
        logprobs=True,
        top_logprobs=20,
        chat_template_kwargs={"enable_thinking": thinking},
        tools=tools,
        messages=[{"role": "user", "content": question}],
    )
    if system:
        body["messages"].insert(0, {"role": "system", "content": system})
    body |= more or {}
    if seed is not None:
        body |= dict(temperature=1, top_p=0.95, top_k=20, seed=seed) | (more or {})
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        json.dumps(body).encode(),
        {
            "Content-Type": "application/json",
            "Authorization": "Bearer k",
            **(headers or {}),
        },
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        reply = json.load(r)
    top = ((reply["choices"][0].get("logprobs") or {}).get("content") or [{}])[0].get(
        "top_logprobs"
    ) or []
    p = {t["token"]: math.exp(t["logprob"]) for t in top}
    usage = reply["usage"]
    message = reply["choices"][0]["message"]
    calls = []
    for c in message.get("tool_calls") or []:
        try:
            args = json.loads(c["function"]["arguments"] or "{}")
        except ValueError:
            args = {}
        calls.append((c["function"]["name"], args if isinstance(args, dict) else {}))
    from tool_prompts import well_formed

    return dict(
        n=usage["completion_tokens"],
        first=((reply["choices"][0].get("logprobs") or {}).get("content") or [{}])[
            0
        ].get("token"),
        call=well_formed(calls, tools),
        raw_calls=len(calls),
        calls=calls,
        finish=reply["choices"][0].get("finish_reason"),
        text=message.get("content"),
        tokens=usage["prompt_tokens"],
        cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
        p_call=round(p.get("<tool_call>", 0.0), 4),
        top=[(k, round(v, 3)) for k, v in list(p.items())[:5]],
    )


FILLER = "請先讀這段話再回答。天氣預報由氣象站的觀測、衛星影像和數值模式合成，預報的時間越長，誤差越大。"
CASES = {  # the requests before the question that fill the cache; each case has a server and a home of its own
    "own": [],
    "thinking": [QUESTION],
    "short": ["你好"],
    "longer": [FILLER + QUESTION],
    "long600": [FILLER * 14 + QUESTION],
    "long3000": [FILLER * 70 + QUESTION],
    # requests of 129 to 191 tokens: their last checkpoint is the one the question can use, computed in a span of another length
    "hi": ["Hi"],
    "mid1": ["請問台北和高雄哪一個比較熱？"],
    "mid2": ["What should I wear in Taipei today, and do I need an umbrella?"],
    "mid3": ["現在天気如何？台南、台中、高雄、新竹、花蓮、台東，都幫我看一下。"],
    "rounds8": [f"第{i}輪：{FILLER * i}{QUESTION}" for i in range(1, 9)],
}


def start(model: str, tree: Path, out: Path, name: str):
    """A server of ``tree`` with a home of its own."""
    from yunshu_verify.target import Server

    env = {
        "PYTHONPATH": f"{tree / 'python'}:{tree}",
        "FT_OUT": str(out),
        "FT_CASE": name,
        "MLX_ENABLE_INT8_QMM": "0",  # what the engine sets; trees from before 12-18 do not
    }
    argv = [
        sys.executable,
        str(Path(__file__).resolve()),
        "serve-with-dumps",
        "serve",
        "-m",
        model,
        "--host",
        "127.0.0.1",
    ]
    for kv in (
        "YUNSHU_CONSOLE=0",
        "YUNSHU_AUTH_DISABLED=1",
        "YUNSHU_APC_DISK=0",
        "YUNSHU_APC_MEMORY_GB=4",
        *os.environ.get("FT_SET", "").split(),  # a planted defect
    ):
        argv += ["--set", kv]
    home = out / f"home-{name}"
    home.mkdir(parents=True, exist_ok=True)
    srv = Server(
        Path(model),
        {},
        out / f"server-{name}.log",
        argv=[*argv, "--port"],
        proc_env=env,
        home=str(home),
    )
    srv.wait_ready()
    return srv, home


def options(model: str, tree: Path, out: Path, n: int, tokens: int) -> int:
    """What a user can do today about the prompt of B-575: every way asked ``n`` times, cold and after a greeting; and each way on a question that needs no tool."""
    import copy
    import time

    label = tree.name
    better = copy.deepcopy(TOOLS)
    better[0]["function"]["description"] = (
        "Get the current weather of a city. Call this whenever the user asks about weather, temperature or rain."
    )
    rule = "You can call the given tools. When a question needs current data that a tool provides, call the tool at once."
    ways = {
        "as asked": {},
        "a system line": dict(system=rule),
        "a fuller tool description": dict(tools=better),
        "temperature 0": dict(more=dict(temperature=0)),
        "temperature 0.3": dict(more=dict(temperature=0.3)),
        "thinking on": dict(thinking=True, tokens=600),
        "tool_choice required": dict(more=dict(tool_choice="required")),
    }
    off = {"X-Yunshu-Cache-Store": "off"}
    srv, home = start(model, tree, out, f"{label}-options")
    rows = []
    try:
        for state in os.environ.get("FT_STATES", "cold").split(
            ","
        ):  # one state for one server: the engine replays the end of a repeated prompt
            for name, how in ways.items():
                if state == "restored":
                    ask(
                        srv.url,
                        srv.model_id,
                        "你好",
                        **{**how, "tokens": 48, "more": None},
                    )
                for question, need in (
                    (QUESTION, True),
                    ("寫兩句關於下雨的詩。", False),
                ):
                    count = n if need else n // 4
                    if name == "temperature 0":
                        count = 1
                    t0 = time.time()
                    got = [
                        ask(
                            srv.url,
                            srv.model_id,
                            question,
                            headers=off,
                            seed=None if name == "temperature 0" else i + 1,
                            **{"tokens": tokens, **how},
                        )
                        for i in range(count)
                    ]
                    called = sum(g["call"] is not None for g in got)
                    row = dict(
                        state=state,
                        way=name,
                        need=need,
                        called=called,
                        of=count,
                        cached=sorted({g["cached"] for g in got}),
                        tokens=sum(g["n"] for g in got) / count,
                        seconds=(time.time() - t0) / count,
                        answers=got,
                    )
                    rows.append(row)
                    print(
                        f"{state:9}{name:28}{'needs the tool' if need else 'needs none':15} called {called} of {count}, cached {row['cached']}, {row['tokens']:.0f} tokens, {row['seconds']:.2f} s an answer",
                        flush=True,
                    )
                    (out / f"options-{label}-{state}.json").write_text(
                        json.dumps(rows, ensure_ascii=False)
                    )
    finally:
        srv.stop(graceful=False)
    subprocess.run(["rm", "-rf", str(home)], check=False)
    return 0


def served_suite(model: str, tree: Path, out: Path, n: int, tokens: int) -> int:
    """The 160 tool prompts on a real server: cold, and with the checkpoint a short greeting with the same tools left."""
    from tool_prompts import prompts

    label = tree.name + ("-more" if os.environ.get("FT_MORE") else "")
    srv, home = start(model, tree, out, f"{label}-suite")
    cold = {"X-Yunshu-Cache": "off", "X-Yunshu-Cache-Store": "off"}
    try:
        for state in ("cold", "restored"):
            rows, seen = [], set()
            for i, p in enumerate(prompts(bool(os.environ.get("FT_MORE")))):
                key = json.dumps(p["tools"])
                if state == "restored" and key not in seen:
                    seen.add(key)
                    for hello in ("你好", "Hello, how are you today?"):
                        ask(srv.url, srv.model_id, hello, tokens=48, tools=p["tools"])
                headers = cold if state == "cold" else {"X-Yunshu-Cache-Store": "off"}
                answers = [
                    ask(
                        srv.url,
                        srv.model_id,
                        p["question"],
                        tokens=tokens,
                        tools=p["tools"],
                        seed=1000 * i + k,
                        headers=headers,
                    )
                    for k in range(n)
                ]
                rows.append(
                    dict(
                        id=p["id"],
                        expect=p["expect"],
                        tokens=answers[0]["tokens"],
                        cached=answers[0]["cached"],
                        p_call=answers[0]["p_call"],
                        top=answers[0]["top"],
                        answers=answers,
                    )
                )
                (out / f"suite-{label}-{state}.json").write_text(
                    json.dumps(rows, ensure_ascii=False)
                )
            print(
                label,
                state,
                verdict(rows),
                f"{sum(r['cached'] > 0 for r in rows)} of {len(rows)} prompts from a checkpoint",
                flush=True,
            )
    finally:
        srv.stop(graceful=False)
    subprocess.run(["rm", "-rf", str(home)], check=False)
    return 0


def served(model: str, tree: Path, out: Path, n: int, tokens: int) -> int:
    rows = (
        json.loads((out / "served.json").read_text())
        if (out / "served.json").is_file()
        else []
    )
    label = tree.name
    rows = [r for r in rows if r["tree"] != label]
    answers: dict = {}
    for case, before in CASES.items():
        if os.environ.get("FT_ONLY", case) != case:
            continue
        srv, home = start(model, tree, out, f"{label}-{case}")
        try:
            here = dict(tree=label, case=case)
            off = {"X-Yunshu-Cache": "off", "X-Yunshu-Cache-Store": "off"}
            if case == "own":
                rows.append(
                    here
                    | dict(
                        step="cold", **ask(srv.url, srv.model_id, QUESTION, headers=off)
                    )
                )
            for q in before or [QUESTION]:
                rows.append(
                    here
                    | dict(
                        step="before",
                        **ask(
                            srv.url,
                            srv.model_id,
                            q,
                            thinking=case == "thinking",
                            tokens=48,
                        ),
                    )
                )
            for i in range(3):
                rows.append(
                    dict(
                        tree=label,
                        case=case,
                        step=f"question {i + 1}",
                        **ask(srv.url, srv.model_id, QUESTION),
                    )
                )
            # sampled answers; nothing of theirs is stored, so all of them start from the state the question had
            state = "restored" if rows[-1]["cached"] else "cold"
            if case == "own" or state == "restored":
                keep = {"X-Yunshu-Cache-Store": "off"}
                for name, h in (
                    (("cold", off), (state, keep))
                    if case == "own"
                    else ((state, keep),)
                ):
                    got = [
                        ask(
                            srv.url,
                            srv.model_id,
                            QUESTION,
                            tokens=tokens,
                            seed=i + 1,
                            headers=h,
                        )
                        for i in range(n)
                    ]
                    for g in got:
                        g["call60"] = g["call"] if g["n"] <= 60 else None
                    show(f"{label} {case} {name} (cached {got[0]['cached']})", got)
                    answers[f"{label} {case} {name}"] = got
                (out / f"served-sample-{label}.json").write_text(
                    json.dumps(answers, ensure_ascii=False, indent=1)
                )
        finally:
            srv.stop(graceful=False)
        for r in rows[-14:]:
            if r["case"] == case and r["tree"] == label:
                print(json.dumps(r, ensure_ascii=False), flush=True)
        (out / "served.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        subprocess.run(["rm", "-rf", str(home)], check=False)
    return 0


# ---- reading --------------------------------------------------------------------------------------------------------------------------


def read(out: Path) -> int:
    import numpy as np

    if (out / "exact.json").is_file():
        for r in json.loads((out / "exact.json").read_text()):
            print(
                f"{r['name'][:62]:62} P(call) {r['p_call']:.3f}  KL last {r['kl_last']:.3f}  mean of 40 {r['kl_mean40']:.4f}  expert sets changed {r['flips']:5d}, at the last token in layers {r['flips_last']}  {r['top'][:3]}"
            )
    if (out / "served.json").is_file():
        for r in json.loads((out / "served.json").read_text()):
            print(
                f"{r['tree']:12}{r['case']:10}{r['step']:12} {r['tokens']:5d} tokens, {r['cached']:4d} cached  P(call) {r['p_call']:.3f}  {r['top'][:3]}"
            )
    files = sorted(out.glob("ckpt-*.npz"))
    if not files:
        return 0
    load = {f.stem: dict(np.load(f)) for f in files}
    truth = (
        dict(np.load(out / "state-exact.npz"))
        if (out / "state-exact.npz").is_file()
        else {}
    )
    first = next((k for k in load if "-own-" in k), next(iter(load)))

    def far(a, b):
        """kind of array -> (median, largest) relative distance over the layers, and the layers whose shapes or integers differ."""
        kinds: dict = {}
        odd = []
        for name, x in a.items():
            y = b.get(name)
            layer, *rest = name.split(".")
            if y is None or y.shape != x.shape:
                odd.append(name)
                continue
            if not np.issubdtype(x.dtype, np.floating):
                if not np.array_equal(x, y):
                    odd.append(name)
                continue
            norm = float(np.linalg.norm(y)) or 1.0
            kinds.setdefault(".".join(rest[1:]), []).append(
                (float(np.linalg.norm(x - y)) / norm, int(layer))
            )
        return {
            k: (float(np.median([d for d, _ in v])), max(v)) for k, v in kinds.items()
        }, odd

    for name, state in load.items():
        for label, other in ((first, load[first]), ("exact", truth)):
            if other is state or not other:
                continue
            kinds, odd = far(state, other)
            print(
                f"{name} against {label}: "
                + "  ".join(
                    f"{k} {m:.1e} (largest {w:.1e} in layer {i})"
                    for k, (m, (w, i)) in sorted(kinds.items())
                )
                + (f"  OTHER SHAPE OR INTEGERS: {odd[:6]}" if odd else "")
            )
    return 0


def main() -> int:
    if sys.argv[1:2] == ["serve-with-dumps"]:
        return serve_with_dumps(sys.argv[2:])
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "what",
        choices=(
            "ways",
            "whole",
            "whole-tf32",
            "parts",
            "wide",
            "handover",
            "handover-tf32",
            "sample",
            "suite",
            "served",
            "served-suite",
            "options",
            "read",
        ),
    )
    p.add_argument("--model")
    p.add_argument("--tree", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--answers", type=int, default=64)
    p.add_argument("--tokens", type=int, default=96)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.what == "read":
        return read(a.out)
    if a.what == "ways":
        return ways(a.model, a.out)
    if a.what in ("handover", "handover-tf32"):
        return handover(a.model, a.out, a.what == "handover-tf32")
    if a.what == "wide":
        return whole(a.model, a.out, False, wide=True)
    if a.what in ("whole", "whole-tf32", "parts"):
        return whole(a.model, a.out, a.what != "whole", a.what == "parts")
    if a.what in ("sample", "suite"):
        return (sample if a.what == "sample" else suite)(
            a.model, a.out, a.answers, a.tokens
        )
    run = {"served": served, "options": options}.get(a.what, served_suite)
    return run(a.model, a.tree.resolve(), a.out, a.answers, a.tokens)


if __name__ == "__main__":
    sys.exit(main())
