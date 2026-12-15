"""Eligibility decision oracle (MS-058): what every fast-kernel predicate answers, recorded and replayed.

``record`` wraps the predicates as they are on the checked-out tree, drives a real engine (load, one generation, a concurrent
pair) and a deterministic synthetic sweep, and writes ``{predicate: {descriptor: answer}}`` plus the sweep as run-length
bit strings. ``replay`` rebuilds each descriptor as lightweight stand-ins (shape / dtype carriers, real class identity) and
asks the same public function on the current tree: the table recorded on the base commit must replay identically on the head.

    gpuq submit ... -- python scripts/research/elig_oracle.py record --model <dir> --label 27b --out <json>
    python scripts/research/elig_oracle.py replay --table <json>      # CPU-capable (needs the mlx package, no GPU work)

Never run record outside gpuq: it loads a checkpoint on the GPU.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import itertools
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402

ALIAS = {"bf16": "bfloat16", "f16": "float16", "f32": "float32", "u8": "uint8"}


class _Dtypes(dict):
    def __missing__(self, name):
        return getattr(mx, ALIAS.get(name, name))


class _DNames:
    @staticmethod
    def get(dtype, default=None):
        name = str(dtype).split(".")[-1]
        return {v: k for k, v in ALIAS.items()}.get(name, name)


DTYPES = _Dtypes()
DNAME = _DNames()


class Arr:
    """Shape / dtype stand-in for an array (predicates read nothing else)."""

    def __init__(self, shape, dtype):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.ndim = len(self.shape)


def d_arr(a: Any) -> Any:
    if a is None:
        return None
    return [list(a.shape), DNAME.get(a.dtype, str(a.dtype))]


def r_arr(d: Any) -> Any:
    return None if d is None else Arr(d[0], DTYPES[d[1]])


def d_linear(m: Any) -> dict:
    return {
        "cls": type(m) is nn.QuantizedLinear,
        "weight": d_arr(m.get("weight")),
        "scales": d_arr(m.get("scales")),
        "biases": d_arr(getattr(m, "biases", None)),
        "bias": "bias" in m,
        "bits": getattr(m, "bits", None),
        "gs": getattr(m, "group_size", None),
        "mode": getattr(m, "mode", None),
    }


def r_linear(d: dict, cls: type | None = None) -> Any:
    cls = cls if cls is not None else (nn.QuantizedLinear if d["cls"] else nn.Module)
    m = cls.__new__(cls)
    nn.Module.__init__(m)
    for key in ("weight", "scales"):
        if d[key] is not None:
            dict.__setitem__(m, key, r_arr(d[key]))
    if d["biases"] is None:
        object.__setattr__(m, "biases", None)
    else:
        dict.__setitem__(m, "biases", r_arr(d["biases"]))
    if d["bias"]:
        dict.__setitem__(m, "bias", Arr((1,), mx.bfloat16))
    for key, attr in (("bits", "bits"), ("gs", "group_size"), ("mode", "mode")):
        if d[key] is not None:
            object.__setattr__(m, attr, d[key])
    return m


def _ql(
    n: int,
    k: int,
    bits: int,
    gs: int,
    mode: str | None,
    biases: str | None,
    scales: str,
    bias: bool,
    switch: bool = False,
) -> dict:
    lead = [4] if switch else []
    return {
        "cls": not switch,
        "weight": [lead + [n, k * bits // 32], "u8"],
        "scales": [lead + [n, k // gs], scales],
        "biases": None if biases is None else [lead + [n, k // gs], biases],
        "bias": bias,
        "bits": bits,
        "gs": gs,
        "mode": mode,
    }


class Spec:
    """One predicate: its module, how to describe a live call, rebuild a descriptor and the sweep of descriptors."""

    def __init__(self, module: str, name: str, describe, call, sweep):
        self.module, self.name, self.describe, self.call, self.sweep = (
            module,
            name,
            describe,
            call,
            sweep,
        )
        self.key = f"{module.split('yunshu_engine.kernels.')[-1]}.{name}"

    def fn(self):
        mod = importlib.import_module(self.module)
        if hasattr(mod, self.name):
            return getattr(mod, self.name)
        return head_fn(
            mod, self.name
        )  # the named function was removed: the question goes to kernels.select directly


# ── descriptors per predicate kind ─────────────────────────────────────────────────────────────────────────────

M_GRID = [*range(1, 11), 16, 17, 24, 25, 32, 33]
K_GRID = [64, 128, 256, 512, 576, 1024, 2048, 2560, 4096, 5120, 16384, 17408]
N_GRID = [
    4,
    16,
    64,
    100,
    1000,
    1024,
    2048,
    4096,
    4100,
    16383,
    16384,
    17408,
    65536,
    152064,
]
BITS = [2, 3, 4, 5, 6, 8]
GS = [32, 64, 128]
FLOATS = ["bf16", "f16", "f32"]


def scalar6_sweep():
    for m, k, n, bits, gs, dt in itertools.product(
        M_GRID, K_GRID, N_GRID, BITS, GS, FLOATS
    ):
        yield [m, k, n, bits, gs, dt]


def scalar6_describe(M, K, N, bits, group_size, dtype):
    return [
        int(M),
        int(K),
        int(N),
        int(bits),
        int(group_size),
        DNAME.get(dtype, str(dtype)),
    ]


def scalar6_call(fn, d):
    return fn(d[0], d[1], d[2], d[3], d[4], DTYPES[d[5]])


def quad_sweep():
    for bits, gs, k, mode, hb, dt, sdt in itertools.product(
        BITS,
        GS,
        [32, 64, 128, 256],
        ["affine", "mxfp4"],
        [True, False],
        FLOATS,
        ["bf16", "f16", "f32", "u8"],
    ):
        yield [bits, gs, k, mode, hb, dt, sdt]


def quad_describe(bits, group_size, k, mode, has_biases, dtype, scale_dtype):
    return [
        int(bits),
        int(group_size),
        int(k),
        mode,
        bool(has_biases),
        DNAME.get(dtype),
        DNAME.get(scale_dtype),
    ]


def quad_call(fn, d):
    return fn(d[0], d[1], d[2], d[3], d[4], DTYPES[d[5]], DTYPES[d[6]])


LIN_N = [16, 1024, 17408]
LIN_K = [64, 128, 256, 512, 2560, 5120]


def linear_x_sweep():
    """(linear descriptor, x descriptor) pairs: layout x dtype x mode x bias combinations the row / sg8 predicates branch on."""
    for bits, gs, mode, biases, sdt, bias, n, k, xdt in itertools.product(
        BITS,
        GS,
        ["affine", "mxfp4", "mxfp8", None],
        ["bf16", "f16", None],
        ["bf16", "f16", "u8"],
        [False, True],
        LIN_N,
        LIN_K,
        ["bf16", "f16"],
    ):
        if mode in ("mxfp4", "mxfp8") and (bits not in (4, 8) or gs != 32):
            continue
        lin = _ql(n, k, bits, gs, mode, biases, sdt, bias)
        yield [lin, [[3, k], xdt]]
    for k in (64, 128, 4096):  # x whose last axis is not the layer's K
        yield [
            _ql(1024, k, 4, 64, "affine", "bf16", "bf16", False),
            [[3, k + 8], "bf16"],
        ]


def linear_x_describe(linear, x):
    return [d_linear(linear), d_arr(x)]


def linear_x_call(fn, d):
    return fn(r_linear(d[0]), r_arr(d[1]))


def linear_sweep():
    for lin, _ in linear_x_sweep():
        yield [lin]
    yield [_ql(1024, 256, 4, 64, "affine", "bf16", "bf16", False) | {"cls": False}]
    yield [_ql(1024, 256, 4, 64, "affine", "bf16", "bf16", False) | {"mode": None}]


def linear_describe(linear):
    return [d_linear(linear)]


def linear_call(fn, d):
    return fn(r_linear(d[0]))


def switch_sweep():
    for bits, gs, mode, biases, sdt, bias, n, k, dt in itertools.product(
        BITS,
        GS,
        ["affine", "mxfp4", None],
        ["bf16", "f16", None],
        ["bf16", "f16"],
        [False, True],
        [8, 100, 1024, 2048],
        LIN_K,
        FLOATS,
    ):
        yield [_ql(n, k, bits, gs, mode, biases, sdt, bias, switch=True), dt]


def switch_describe(linear, dtype):
    return [d_linear(linear), DNAME.get(dtype, str(dtype))]


def switch_call(fn, d):
    return fn(r_linear(d[0], nn.Module), DTYPES[d[1]])


def rms_sweep():
    for rows, dim, dt, wdt, bdt, exact, wshape_ok in itertools.product(
        [1, 3],
        [64, 4096, 4160, 5120, 16384, 16448, 4100],
        FLOATS,
        FLOATS,
        FLOATS,
        [True, False],
        [True, False],
    ):
        yield [
            [[rows, dim], dt],
            [[rows, dim], bdt],
            [[dim if wshape_ok else dim + 1], wdt],
            exact,
        ]
    yield [[[3, 4160], "bf16"], [[3, 4128], "bf16"], [[4160], "bf16"], True]


def rms_describe(a, b, norm):
    return [d_arr(a), d_arr(b), d_arr(norm.weight), type(norm) is nn.RMSNorm]


class _FakeNorm(nn.RMSNorm):
    pass


def rms_call(fn, d):
    cls = nn.RMSNorm if d[3] else _FakeNorm
    norm = cls.__new__(cls)
    nn.Module.__init__(norm)
    dict.__setitem__(norm, "weight", r_arr(d[2]))
    return fn(r_arr(d[0]), r_arr(d[1]), norm)


def linears_x_sweep():
    for bits, gs, n1, n2, k, rows, dt, sdt, mode in itertools.product(
        [4, 5, 6],
        GS,
        [4096, 8192],
        [4096, 1000],
        [512, 2560, 5120],
        [1, 2, 4, 8, 9],
        ["bf16", "f16", "f32"],
        ["bf16", "f16"],
        ["affine", "mxfp4"],
    ):
        a = _ql(n1, k, bits, gs, mode, "bf16", sdt, False)
        b = _ql(n2, k, bits, gs, mode, "bf16", sdt, False)
        yield [[a, b], [[1, rows, k], dt], True]
        yield [[a, b], [[1, rows, k], dt], False]
    yield [
        [_ql(4096, 512, 4, 64, "affine", "bf16", "bf16", False)],
        [[1, 4, 512], "bf16"],
        True,
    ]


def linears_x_describe(linears, x):
    return [[d_linear(m) for m in linears], d_arr(x), None]


def swiglu_describe(gate, up, x):
    return [d_linear(gate), d_linear(up), d_arr(x)]


def swiglu_sweep():
    for bits, gs, n, k, rows, dt, sdt, mode, bias, same in itertools.product(
        [4, 5, 8],
        GS,
        [1024, 4096, 17408],
        [512, 2560, 5120],
        [1, 4, 8, 9],
        FLOATS,
        ["bf16", "f16"],
        ["affine", "mxfp4"],
        [False, True],
        [True, False],
    ):
        g = _ql(n, k, bits, gs, mode, "bf16", sdt, bias)
        u = _ql(n if same else n + 8, k, bits, gs, mode, "bf16", sdt, False)
        yield [g, u, [[1, rows, k], dt]]
        yield [g, u, [[rows, k], dt]]


def swiglu_call(fn, d):
    return fn(r_linear(d[0]), r_linear(d[1]), r_arr(d[2]))


def group_describe(linears, x):
    return [[d_linear(m) for m in linears], d_arr(x)]


def group_call(fn, d):
    return fn([r_linear(m) for m in d[0]], r_arr(d[1]))


def group_sweep():
    for item in linears_x_sweep():
        yield item[:2]


def _sdpa_cases():
    for ndim, batch, d, hq_hk, q_len, k_len, dt, kdt, bits in itertools.product(
        [4, 3],
        [1, 2],
        [128, 256],
        [(24, 4), (48, 8), (6, 1), (5, 2), (8, 0), (64, 1), (2, 1)],
        [0, 1, 2, 5, 8, 9, 16, 17, 40, 128],
        [1, 5, 8, 100, 2048],
        FLOATS,
        FLOATS,
        [False, True],
    ):
        hq, hk = hq_hk
        if ndim == 4:
            qs, ks = [batch, hq, q_len, d], [batch, hk, k_len, d]
        else:
            qs, ks = [hq, q_len, d], [hk, k_len, d]
        yield [[qs, dt], [ks, kdt], bits]
    yield [[[1, 6, 4, 256], "bf16"], [[1, 1, 100, 128], "bf16"], False]
    yield [[[1, 6, 4, 128], "bf16"], [[1, 1, 100, 256], "bf16"], False]


class _Cache:
    def __init__(self, bits: bool):
        if bits:
            self.bits = 4


def sdpa_describe(queries, keys, cache):
    return [
        d_arr(queries) if getattr(queries, "ndim", None) is not None else None,
        d_arr(keys) if getattr(keys, "ndim", None) is not None else None,
        bool(cache is not None and hasattr(cache, "bits")),
    ]


def sdpa_call(fn, d):
    return fn(r_arr(d[0]), r_arr(d[1]), _Cache(d[2]) if d[2] else None)


def _spec_list() -> list[Spec]:
    specs: list[Spec] = []
    for tree in ("omlx", "omlx_q4"):
        vq = f"yunshu_engine.kernels.{tree}.verify_qmm"
        specs += [
            Spec(vq, name, scalar6_describe, scalar6_call, scalar6_sweep)
            for name in ("sg8_eligible", "mma_eligible", "vk_eligible")
        ]
        specs += [
            Spec(vq, "_add_rms_eligible", rms_describe, rms_call, rms_sweep),
            Spec(vq, "sg8_group_eligible", group_describe, group_call, group_sweep),
            Spec(vq, "sg8_swiglu_eligible", swiglu_describe, swiglu_call, swiglu_sweep),
        ]
        rq = f"yunshu_engine.kernels.{tree}.row_exact_qmv"
        specs += [
            Spec(rq, "quad_supported", quad_describe, quad_call, quad_sweep),
            Spec(rq, "_fp_supported", linear_x_describe, linear_x_call, linear_x_sweep),
            Spec(
                rq,
                "_kernel_supported",
                linear_x_describe,
                linear_x_call,
                linear_x_sweep,
            ),
            *(
                [Spec(rq, "_quad_ok", linear_x_describe, linear_x_call, linear_x_sweep)]
                if tree == "omlx"
                else []
            ),  # the q4 tree has no STOCK_QUAD_K: its callers never ask
            Spec(rq, "row_supported", linear_x_describe, linear_x_call, linear_x_sweep),
        ]
        specs.append(
            Spec(
                f"yunshu_engine.kernels.{tree}.moe_verify_gather",
                "supported",
                switch_describe,
                switch_call,
                switch_sweep,
            )
        )
    specs.append(
        Spec(
            "yunshu_engine.kernels.omlx.verify_sdpa_split",
            "_eligible",
            sdpa_describe,
            sdpa_call,
            _sdpa_cases,
        )
    )
    specs.append(
        Spec(
            "yunshu_engine.kernels.omlx.packed_linear",
            "eligible",
            linear_describe,
            linear_call,
            linear_sweep,
        )
    )
    specs.append(
        Spec(
            "yunshu_engine.kernels.int_code_linear",
            "eligible",
            linear_describe,
            linear_call,
            linear_sweep,
        )
    )
    return specs


def head_fn(mod, name):
    """The recorded question ``name`` asked of the registry (the base tree's private predicate no longer exists on the head)."""
    from yunshu_engine.kernels import select

    def scalar6(impl):
        return lambda m, k, n, bits, gs, dtype: select.accepts(
            "verify.qmm", impl, (int(m), int(k), int(n)), dtype, (int(bits), int(gs))
        )

    def row(impl):
        return lambda linear, x: select.accepts(
            f"qmv.row.{mod.VARIANT}", impl, x.shape, x.dtype, None, linear=linear
        )

    def armed(fn):
        return lambda *a: mod._is_armed() and fn(*a)

    if name == "eligible":
        impl = (
            ("linear.packed", "q4g64")
            if mod.__name__.endswith("packed_linear")
            else ("linear.int_code", "tile")
        )
        return lambda linear: (
            linear is not None and select.accepts(*impl, (), None, None, linear=linear)
        )
    table = {
        "sg8_eligible": scalar6("sg8"),
        "mma_eligible": scalar6("mma"),
        "vk_eligible": scalar6("vk"),
        "_add_rms_eligible": lambda a, b, norm: select.accepts(
            "verify.add_rms", "fused", a.shape, a.dtype, None, b=b, norm=norm
        ),
        "sg8_group_eligible": armed(
            lambda linears, x: select.accepts(
                "verify.qmm", "sg8-group", x.shape, x.dtype, None, linears=linears
            )
        ),
        "sg8_swiglu_eligible": armed(
            lambda gate, up, x: select.accepts(
                "verify.qmm", "sg8-swiglu", x.shape, x.dtype, None, gate=gate, up=up
            )
        ),
        "quad_supported": lambda bits, gs, k, mode, has_biases, dtype, scale_dtype: (
            select.accepts(
                f"qmv.row.{mod.VARIANT}",
                "quad",
                (k,),
                dtype,
                (bits, gs, mode, has_biases, scale_dtype),
            )
        ),
        "_fp_supported": row("fp"),
        "_kernel_supported": row("kernel"),
        "_quad_ok": row("quad-linear"),
        "supported": lambda linear, dtype: select.accepts(
            "moe.verify_gather", "switch", (), dtype, None, linear=linear
        ),
    }
    return table[name]


SPECS = _spec_list()
ARMED = ("sg8_swiglu_eligible", "sg8_group_eligible")


def sdpa_key(d: list) -> str:
    return json.dumps(d, sort_keys=True, separators=(",", ":"))


def evaluate(spec: Spec, d: list) -> Any:
    """Ask the CURRENT function the question ``d`` describes (``armed`` is carried by the descriptor's tail for the two armed-gated ones)."""
    mod = importlib.import_module(spec.module)
    fn = spec.fn()
    if spec.name in ARMED:
        saved = mod._is_armed
        mod._is_armed = lambda: True
        try:
            r = spec.call(fn, d)
        finally:
            mod._is_armed = saved
    else:
        r = spec.call(fn, d)
    return int(r) if not isinstance(r, bool) else bool(r)


def rle(bits: list[int]) -> list[int]:
    """Run lengths of a 0/1 sequence starting with a run of zeros (possibly empty)."""
    out: list[int] = []
    cur = 0
    n = 0
    for b in bits:
        if b == cur:
            n += 1
        else:
            out.append(n)
            cur, n = b, 1
    out.append(n)
    return out


def sweep_runs(spec: Spec) -> dict:
    results: list[int] = []
    count = 0
    for d in spec.sweep():
        results.append(int(evaluate(spec, d)))
        count += 1
    values = sorted(set(results))
    return {
        "n": count,
        "values": values,
        "rle": rle([1 if r else 0 for r in results]),
        "ints": results if values not in ([0], [1], [0, 1]) else None,
    }


# ── record ─────────────────────────────────────────────────────────────────────────────────────────────────────


def install_recorders(live: dict[str, dict[str, Any]]) -> list:
    restore = []
    for spec in SPECS:
        mod = importlib.import_module(spec.module)
        orig = getattr(mod, spec.name)

        def make(spec=spec, orig=orig, mod=mod):
            def wrapped(*a, **k):
                r = orig(*a, **k)
                d = spec.describe(*a, **k)
                if spec.name in ARMED:
                    d = [*d, bool(mod._is_armed())]
                live.setdefault(spec.key, {})[sdpa_key(d)] = (
                    int(r) if not isinstance(r, bool) else bool(r)
                )
                return r

            return wrapped

        setattr(mod, spec.name, make())
        restore.append((mod, spec.name, orig))
    return restore


async def drive(model: str, concurrent: int) -> None:
    from yunshu_engine import settings
    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig
    from yunshu_verify.refequiv import worker

    settings.set_override("YUNSHU_APC_MEMORY_GB", 1.0)
    settings.set_override("YUNSHU_APC_DISK", False)
    engine = Engine(model, EngineConfig(prefill_step_size=2048))
    await engine.start()
    tok = worker.tokenizer_of(engine)

    async def one(ctx: int, n: int) -> None:
        async for _ in engine.generate_stream(
            messages=[
                {
                    "role": "user",
                    "content": worker.prompt_of(tok, ctx)
                    + "\nContinue the story at length.",
                }
            ],
            max_tokens=n,
            temperature=0,
            enable_thinking=False,
        ):
            pass

    await one(512, 48)  # cold prefill + solo decode
    await one(3000, 48)  # a longer prompt: more prefill chunks and a deeper cache
    await asyncio.gather(
        *(one(700 + 40 * i, 48) for i in range(concurrent))
    )  # concurrent rows on the round driver
    await engine.stop()


def record(args) -> int:
    live: dict[str, dict[str, Any]] = {}
    restore = install_recorders(live)
    if args.model:
        asyncio.run(drive(args.model, args.concurrent))
    for mod, name, orig in restore:
        setattr(mod, name, orig)
    table: dict[str, Any] = {"live": live, "sweep": {}}
    for spec in SPECS if args.sweep else ():
        table["sweep"][spec.key] = sweep_runs(spec)
    # a live answer must equal a fresh replay of its own descriptor (the rebuild must not change an answer)
    bad = []
    by_key = {s.key: s for s in SPECS}
    for key, rows in live.items():
        for dkey, answer in rows.items():
            d = json.loads(dkey)
            spec = by_key[key]
            if spec.name in ARMED:
                armed, d = d[-1], d[:-1]
                if not armed:
                    continue
            if evaluate(spec, d) != answer:
                bad.append((key, dkey, answer))
    table["rebuild_mismatches"] = bad[:20]
    Path(args.out).write_text(json.dumps(table, separators=(",", ":")))
    print(
        json.dumps(
            {
                "live_predicates": len(live),
                "live_rows": sum(len(v) for v in live.values()),
                "rebuild_mismatches": len(bad),
            }
        )
    )
    print("complete" if not bad else "REBUILD MISMATCH")
    return 0 if not bad else 1


def replay(table: dict) -> list[str]:
    problems = []
    by_key = {s.key: s for s in SPECS}
    for key, rows in table["live"].items():
        spec = by_key[key]
        for dkey, answer in rows.items():
            d = json.loads(dkey)
            if spec.name in ARMED:
                armed, d = d[-1], d[:-1]
                if not armed:
                    continue
            got = evaluate(spec, d)
            if got != answer:
                problems.append(f"live {key} {dkey[:200]}: recorded {answer} now {got}")
    for key, rec in table["sweep"].items():
        spec = by_key[key]
        now = sweep_runs(spec)
        if now != rec:
            problems.append(
                f"sweep {key}: recorded n={rec['n']} values={rec['values']} now n={now['n']} values={now['values']}"
            )
    return problems


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--model", default="")
    r.add_argument(
        "--sweep",
        action="store_true",
        help="also record the synthetic sweep (once per tree is enough)",
    )
    r.add_argument("--concurrent", type=int, default=4)
    r.add_argument("--out", required=True)
    t = sub.add_parser("selftest")
    t.add_argument("--model", default="")
    t.add_argument("--concurrent", type=int, default=4)
    p = sub.add_parser("replay")
    p.add_argument("--table", nargs="+", required=True)
    ns = ap.parse_args()
    if ns.cmd == "record":
        sys.exit(record(ns))
    if (
        ns.cmd == "selftest"
    ):  # record then replay on the same tree: the stand-in rebuild must not change an answer
        ns.sweep, ns.out = True, "elig_selftest.json"
        if record(ns):
            sys.exit(1)
        ns.table = [ns.out]
    bad = []
    for t in ns.table:
        bad += replay(json.loads(Path(t).read_text()))
    print("\n".join(bad) or "identical")
    sys.exit(1 if bad else 0)
