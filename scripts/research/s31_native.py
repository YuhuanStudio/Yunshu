"""SPEC-31 native-ANE pilot: do the encoder rerankers and the Qwen3-0.6B programs compile, match the host reference, and how fast?

No Core ML, no MLX: numpy + the native runtime (python/yunshu_engine/ane/native) only. Run through gpuq (ANE shares memory bandwidth).

  s31_native.py pilot --cache DIR --out FILE [--models bge-base,bge-m3,q3-embed,q3-rerank] [--reps 8]
  s31_native.py dry                       (CPU: build every program text at a small size, print sizes, no device)

Per model: a compile ladder (layers per program, largest first, T=128), then parity of the device against the fp32 host reference
on a fixed workload (score error / rank agreement for rerankers, cosine for the embedder), then alone latency per bucket with
the device-only milliseconds and process CPU seconds per call, and the weight bytes one pass streams.
A model that cannot be compiled is a recorded typed row (UnavailableError text), not a crash; exit status is nonzero when no
model produced a measurement or the host reference itself failed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "python"))
sys.path.insert(0, str(HERE.parents[1] / "python"))
from yunshu_verify import paths as host  # noqa: E402

MODELS = {
    "bge-base": (str(host.MODELS_PRIMARY / "bge-reranker-base"), "enc", (12, 6, 3, 1)),
    "bge-m3": (
        str(host.MODELS_PRIMARY / "bge-reranker-v2-m3-mlx-affine8"),
        "enc",
        (24, 12, 6, 3, 1),
    ),
    "q3-embed": (
        str(host.MODELS_PRIMARY / "Qwen3-Embedding-0.6B"),
        "embed",
        (28, 14, 7, 4, 1),
    ),
    "q3-rerank": (
        str(host.MODELS_PRIMARY / "Qwen3-Reranker-0.6B"),
        "rerank",
        (28, 14, 7, 4, 1),
    ),
}

PARAGRAPH = (
    "The quarterly review covers three themes. First, the local inference server now answers most requests "
    "without leaving the machine, which cut the median response time and removed the per-token bill. Second, "
    "the retrieval index grew to forty thousand chunks, so reranking the top candidates matters more than "
    "embedding speed. Third, voice input and spoken replies must feel instant, because a pause longer than a "
    "second breaks the conversation. The next milestone is to run all of these beside the main model without "
    "slowing it down."
)
QUERY = "how many people live in berlin"
PASSAGES = [
    "Berlin had a population of about 3.7 million people in 2022, making it the largest city in Germany.",
    "Canberra is the capital city of Australia, located between Sydney and Melbourne.",
    "Vaccines train the immune system by exposing it to a harmless piece of a pathogen so antibodies form.",
    "The sky looks blue because molecules scatter short blue wavelengths of sunlight more than red ones.",
    "Pride and Prejudice is an 1813 novel by Jane Austen about Elizabeth Bennet and Mr Darcy.",
    "Place the egg in boiling water for about nine minutes, then cool it in cold water before peeling.",
    "Earthquakes happen when tectonic plates suddenly slip along a fault and release stored energy.",
    "The Berlin Wall fell on 9 November 1989 after East Germany opened its borders.",
    "The recipe calls for two cups of flour, one cup of sugar and a pinch of salt.",
    "Stock markets closed mixed on Friday as investors waited for the inflation report.",
]


def docs20() -> list[str]:
    """Twenty candidate passages: ten distinct ones (one answers the query, one is on topic) and ten longer variants of them."""
    return PASSAGES + [f"{p} {PARAGRAPH[: 40 + 9 * i]}" for i, p in enumerate(PASSAGES)]


def texts32() -> list[str]:
    return [PARAGRAPH + f" Chunk {i}." for i in range(32)]


def weight_bytes(model) -> int:
    """fp16 bytes of every matrix of the compiled programs (what one pass over the weights streams); GQA k/v are replicated per query head."""
    if hasattr(model, "ck"):
        return 2 * sum(
            sum(getattr(lw, f).size for f in ("wq", "wk", "wv", "wo", "w1", "w2"))
            for lw in model.ck.layers
        )
    rep = model.nh // model.nkv
    return 2 * sum(
        lw.wq.size
        + rep * (lw.wk.size + lw.wv.size)
        + lw.wo.size
        + lw.gate.size
        + lw.up.size
        + lw.down.size
        for lw in model.layers
    )


def _groups(model):
    from yunshu_engine.ane.small_models import split_layers

    n = len(model.ck.layers) if hasattr(model, "ck") else len(model.layers)
    return split_layers(n, model.per_program)


def make(name: str, cache: Path, per_program: int):
    from yunshu_engine.ane import small_models as sm

    path, kind, _ = MODELS[name]
    if kind == "enc":
        return sm.EncoderReranker(path, cache, per_program=per_program, pre_scale=1.0)
    return sm.Qwen3Ane(path, kind, cache, per_program=per_program)


def smoke(name: str, m) -> None:
    """Compile the T=128 program(s) and evaluate them once on a real input path (a compile can succeed where the eval does not)."""
    if MODELS[name][1] == "enc":
        m.score_ids([[0, 100, 2, 2, 200, 2]])
    else:
        m.last_states([[1, 2, 3, 4]])


def parity(name: str, m, emit) -> None:
    from yunshu_engine.ane import small_models as sm

    path, kind, _ = MODELS[name]
    if kind == "enc":
        from tokenizers import Tokenizer

        q = "how many people live in berlin"
        docs = [
            "Berlin had a population of about 3.7 million people in 2022, making it the largest city in Germany.",
            "Canberra is the capital city of Australia, located between Sydney and Melbourne.",
            "The Berlin Wall fell on 9 November 1989 after East Germany opened its borders.",
            "The recipe calls for two cups of flour, one cup of sugar and a pinch of salt.",
            "Stock markets closed mixed on Friday as investors waited for the inflation report.",
            "Earthquakes happen when tectonic plates suddenly slip along a fault and release stored energy.",
        ] + docs20()[:6]
        ids = m.encode(q, docs)
        dev = np.array(m.score_ids(ids))
        host = np.array([sm.xlmr_reference(m.ck, i) for i in ids])
        _ = Tokenizer
        emit(
            {
                "model": name, "stage": "parity", "pairs": len(ids), "score_abs_err_max": round(float(np.abs(dev - host).max()), 4),
                "score_abs_err_mean": round(float(np.abs(dev - host).mean()), 4), "score_range": [round(float(host.min()), 3), round(float(host.max()), 3)],
                "top1_same": bool(dev.argmax() == host.argmax()), "order_same": bool((np.argsort(-dev) == np.argsort(-host)).all()),
                "rank_corr": round(float(np.corrcoef(np.argsort(np.argsort(dev)), np.argsort(np.argsort(host)))[0, 1]), 4),
            }
        )  # fmt: skip
        return
    from yunshu_engine.ane.small_models import (
        plan_calls,  # noqa: F401
        split_layers,  # noqa: F401
    )

    host_m = make(name, m.cache, m.per_program)
    host_m.stack = lambda t: _HostStack(host_m)
    if kind == "embed":
        ts = texts32()[:12]
        dev, host = m.embed_texts(ts), host_m.embed_texts(ts)
        c = (dev * host).sum(1)
        emit(
            {
                "model": name,
                "stage": "parity",
                "texts": len(ts),
                "cos_min": round(float(c.min()), 5),
                "cos_mean": round(float(c.mean()), 5),
            }
        )
    else:
        dev, host = (
            np.array(m.rerank_gaps(QUERY, docs20()[:12])),
            np.array(host_m.rerank_gaps(QUERY, docs20()[:12])),
        )
        emit(
            {
                "model": name, "stage": "parity", "pairs": 12, "gap_abs_err_max": round(float(np.abs(dev - host).max()), 4),
                "top1_same": bool(dev.argmax() == host.argmax()), "order_same": bool((np.argsort(-dev) == np.argsort(-host)).all()),
                "gap_range": [round(float(host.min()), 3), round(float(host.max()), 3)],
            }
        )  # fmt: skip


class _HostStack:
    """fp32 numpy reference of the same layers on the same packed inputs (the parity yardstick)."""

    def __init__(self, m):
        self.m = m

    def run(self, side, x):
        from yunshu_engine.ane.qwen3_program import reference_layer

        mask, cos, sin = side
        h = x.T.astype(np.float32)
        for lw in self.m.layers:
            h = reference_layer(
                h, lw, mask, cos, sin, self.m.nh, self.m.nkv, self.m.hd, self.m.eps
            )
        return h.T


def workload(name: str, m):
    kind = MODELS[name][1]
    if kind == "enc":
        docs = [f"{PARAGRAPH[: 60 + 7 * i]} item {i}" for i in range(20)]
        return lambda: m.rerank(QUERY, docs)
    if kind == "embed":
        t = texts32()
        return lambda: m.embed_texts(t)
    d = docs20()
    return lambda: m.rerank(QUERY, d)


def latency(name: str, m, reps: int, emit) -> None:
    fn = workload(name, m)
    fn()  # compiles every bucket the workload needs
    for s in m.stacks.values():
        s.run_ms.clear()
    lat, cpu = [], []
    for _ in range(reps):
        c0, w0 = time.process_time(), time.perf_counter()
        fn()
        lat.append(time.perf_counter() - w0)
        cpu.append(time.process_time() - c0)
    ms = [x for s in m.stacks.values() for x in s.run_ms]
    emit(
        {
            "model": name, "stage": "latency", "buckets": sorted(m.stacks), "p50_s": round(float(np.median(lat)), 4),
            "p95_s": round(float(np.percentile(lat, 95)), 4), "cpu_s_per_call": round(float(np.median(cpu)), 4),
            "device_ms_median_per_program": round(float(np.median(ms)), 2), "device_ms_per_workload": round(float(np.sum(ms)) / reps, 1),
            "weight_bytes_per_pass": weight_bytes(m),
        }
    )  # fmt: skip


def one(a) -> int:
    """One model, one program split, in this process (a device failure retires the native service for the rest of the process)."""
    from yunshu_engine.ane.small_models import UnavailableError

    out = Path(a.out)

    def emit(rec):
        with out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

    name = a.model
    m = make(name, Path(a.cache), a.per_program)
    m.rope_tile = bool(a.rope_tile)
    t0 = time.time()
    try:
        smoke(name, m)
    except UnavailableError as e:
        emit(
            {
                "model": name,
                "stage": "compile",
                "ok": False,
                "per_program": a.per_program,
                "rope_tile": bool(a.rope_tile),
                "why": str(e)[:300],
            }
        )
        return 3
    emit(
        {
            "model": name,
            "stage": "compile",
            "ok": True,
            "per_program": a.per_program,
            "rope_tile": bool(a.rope_tile),
            "programs": len(_groups(m)),
            "compile_and_first_eval_s": round(time.time() - t0, 1),
        }
    )
    try:
        parity(name, m, emit)
        latency(name, m, a.reps, emit)
    except UnavailableError as e:
        emit({"model": name, "stage": "eval", "ok": False, "why": str(e)[:300]})
        return 3
    m.close()
    return 0


def probe(a) -> int:
    """Ablation: the first --layers layers of Qwen3-Embedding with some features skipped; does it compile and evaluate?"""
    from yunshu_engine.ane.small_models import UnavailableError

    m = make("q3-embed", Path(a.cache), a.per_program or a.layers)
    m.layers = m.layers[: a.layers]
    m.rope_tile = bool(a.rope_tile)
    m.w8 = bool(a.w8)
    m.skip = frozenset(x for x in a.skip.split(",") if x)
    rec = {
        "probe": True,
        "layers": a.layers,
        "skip": sorted(m.skip),
        "rope_tile": bool(a.rope_tile),
    }
    try:
        smoke("q3-embed", m)
        h = m.last_states([[1, 2, 3, 4]])
        rec.update(
            ok=True,
            finite=bool(np.isfinite(h).all()),
            norm=round(float(np.linalg.norm(h)), 2),
        )
        rc = 0
    except UnavailableError as e:
        rec.update(ok=False, why=str(e)[:300])
        rc = 3
    with Path(a.out).open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
    return rc


def layer_scan(a) -> int:
    """Child: layer ``--layer`` of Qwen3-Embedding alone on the device, fed with the host fp32 chain's input; reports the
    activation range and the device error against the host layer (no compounding between layers)."""
    from yunshu_engine.ane.qwen3_program import (
        input_shapes,
        packed_causal_mask,
        packed_positions,
        qwen3_program,
        reference_layer,
        rope_tables,
    )
    from yunshu_engine.ane.small_models import UnavailableError, _compile

    m = make("q3-embed", Path(a.cache), 1)
    if a.cal:
        m.calibrate()
    ids = m.encode([PARAGRAPH])[0][:96]
    t = 128
    lens = [len(ids)]
    mask = packed_causal_mask(lens, t)
    cos, sin = rope_tables(packed_positions(lens, t), m.hd, m.theta)
    x = np.zeros((t, m.embed.shape[1]), np.float32)
    x[: len(ids)] = m.embed[np.asarray(ids)]
    for i in range(a.layer):
        x = reference_layer(x, m.layers[i], mask, cos, sin, m.nh, m.nkv, m.hd, m.eps)
    want = reference_layer(
        x, m.layers[a.layer], mask, cos, sin, m.nh, m.nkv, m.hd, m.eps
    )
    rec = {
        "scan": True,
        "layer": a.layer,
        "in_absmax": round(float(np.abs(x[: len(ids)]).max()), 1),
        "out_absmax": round(float(np.abs(want[: len(ids)]).max()), 1),
    }
    try:
        stack = _compile(
            lambda g: qwen3_program(
                [m.layers[a.layer]], t, m.nh, m.nkv, m.hd, eps=m.eps, w8=bool(a.w8),
                scales=[m.scales[a.layer]] if a.cal else None,
            ),
            [range(1)], input_shapes(t, m.embed.shape[1], m.hd), (m.embed.shape[1], t), Path(a.cache),
        )  # fmt: skip
        y = stack.run([mask, cos, sin], np.ascontiguousarray(x.T)).T
        e = np.abs(y[: len(ids)] - want[: len(ids)])
        keep = np.ones(want.shape[1], bool)
        keep[int(np.abs(want[: len(ids)]).max(axis=0).argmax())] = (
            False  # the outlier channel dominates the plain norm
        )
        rest = np.linalg.norm(
            y[: len(ids), keep] - want[: len(ids), keep]
        ) / np.linalg.norm(want[: len(ids), keep])
        rec.update(
            rel_err_without_outlier_channel=round(float(rest), 5),
            w8=bool(a.w8),
            calibrated=bool(a.cal),
        )
        rec.update(
            ok=True,
            abs_err_max=round(float(e.max()), 2),
            rel_err=round(
                float(
                    np.linalg.norm(y[: len(ids)] - want[: len(ids)])
                    / np.linalg.norm(want[: len(ids)])
                ),
                5,
            ),
            device_ms=round(stack.run_ms[-1], 2),
        )
        rc = 0
    except UnavailableError as e:
        rec.update(ok=False, why=str(e)[:200])
        rc = 3
    with Path(a.out).open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
    return rc


def tap_scan(a) -> int:
    """Child: the first attention block of layer ``--layer`` with one intermediate tensor as the program output, against the host fp32
    value of the same tensor: where does the device program first leave the reference?"""
    from yunshu_engine.ane.qwen3_program import (
        input_shapes,
        packed_causal_mask,
        packed_positions,
        qwen3_program,
        reference_layer,
        reference_taps,
        rope_tables,
        tap_channels,
    )
    from yunshu_engine.ane.small_models import UnavailableError, _compile

    m = make("q3-embed", Path(a.cache), 1)
    m.calibrate()
    ids = m.encode([PARAGRAPH])[0][:96]
    t, n = 128, len(ids)
    mask = packed_causal_mask([n], t)
    cos, sin = rope_tables(packed_positions([n], t), m.hd, m.theta)
    x = np.zeros((t, m.embed.shape[1]), np.float32)
    x[:n] = m.embed[np.asarray(ids)]
    for i in range(a.layer):
        x = reference_layer(x, m.layers[i], mask, cos, sin, m.nh, m.nkv, m.hd, m.eps)
    skip = frozenset(v for v in a.skip.split(",") if v)
    want = reference_taps(
        x, m.layers[a.layer], mask, cos, sin, m.nh, m.nkv, m.hd, m.eps, skip=skip
    )[a.tap]
    cols = np.arange(n)
    c_out = tap_channels(a.tap, m.embed.shape[1], m.nh, m.hd, t)
    rec = {
        "skip": sorted(skip),
        "tap": a.tap,
        "layer": a.layer,
        "want_absmax": round(float(np.abs(want[:, :n]).max()), 3),
        "want_absmean": round(float(np.abs(want[:, :n]).mean()), 4),
    }
    try:
        stack = _compile(
            lambda g: qwen3_program([m.layers[a.layer]], t, m.nh, m.nkv, m.hd, eps=m.eps, scales=[m.scales[a.layer]], tap=a.tap, skip=skip),
            [range(1)], input_shapes(t, m.embed.shape[1], m.hd), (c_out, t), Path(a.cache),
        )  # fmt: skip
        y = stack.run([mask, cos, sin], np.ascontiguousarray(x.T)).T.T  # [c_out, t]
        if a.tap in (
            "sc",
            "pr",
        ):  # rows are (head, query): compare the real queries only
            rows = np.concatenate([np.arange(h * t, h * t + n) for h in range(m.nh)])
            d, w = y[rows][:, :n], want[rows][:, :n]
        else:
            d, w = y[:, :n], want[:, :n]
        if a.tap == "sc":
            ok = w > -1e3  # unmasked entries only
            d, w = d[ok], w[ok]
        rec.update(
            ok=True,
            abs_err_max=round(float(np.abs(d - w).max()), 4),
            rel_err=round(
                float(np.linalg.norm(d - w) / max(np.linalg.norm(w), 1e-9)), 5
            ),
        )
        rc = 0
    except UnavailableError as e:
        rec.update(ok=False, why=str(e)[:200])
        rc = 3
    _ = cols
    with Path(a.out).open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
    return rc


def pilot(a) -> int:
    """Orchestrator: every attempt is its own process (a failed device call retires the native service for the process)."""
    import subprocess

    out = Path(a.out)
    Path(a.cache).mkdir(parents=True, exist_ok=True)

    def child(*args) -> int:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            *args,
            "--cache",
            a.cache,
            "--out",
            a.out,
        ]
        return subprocess.run(cmd, timeout=900).returncode

    measured = 0
    for layer in (0, 3):
        for tp in a.taps.split(",") if a.taps else []:
            for skip in a.tap_skips.split(";"):
                child("tap", "--layer", str(layer), "--tap", tp, "--skip", skip)
    if a.scan:
        for layer in range(28):
            child("scan", "--layer", str(layer), "--cal", "1", "--w8", "0")
        for layer in (0, 1, 2, 3, 14, 27):
            child("scan", "--layer", str(layer), "--cal", "1", "--w8", "1")
    for lay, per in a.limits:
        child("probe", "--layers", str(lay), "--per-program", str(per), "--w8", "0")
        child("probe", "--layers", str(lay), "--per-program", str(per), "--w8", "1")
    if a.probe:
        for skip, tile in (
            ("", 0),
            ("", 1),
            ("rope", 0),
            ("qknorm", 0),
            ("rope,qknorm", 0),
            ("qsub", 0),
            ("attn", 0),
            ("mlp", 0),
        ):
            child("probe", "--layers", "1", "--skip", skip, "--rope-tile", str(tile))
    for name in [x for x in a.models.split(",") if x]:
        tiles = (0, 1) if MODELS[name][1] != "enc" else (0,)
        done = False
        for tile in tiles:
            for k in MODELS[name][2]:
                if (
                    child(
                        "one",
                        "--model",
                        name,
                        "--per-program",
                        str(k),
                        "--rope-tile",
                        str(tile),
                        "--reps",
                        str(a.reps),
                    )
                    == 0
                ):
                    done = True
                    break
            if done:
                break
        measured += done
        if not done:
            with out.open("a") as f:
                f.write(
                    json.dumps(
                        {
                            "model": name,
                            "stage": "final",
                            "ok": False,
                            "why": "no program split evaluated on the device",
                        }
                    )
                    + "\n"
                )
    with out.open("a") as f:
        f.write(json.dumps({"complete": True, "measured": measured}) + "\n")
    return 0 if measured else 2


def dry(_a) -> int:
    """CPU only: load every checkpoint, tokenise, plan the calls and build one layer's program text per model."""
    from yunshu_engine.ane import small_models as sm
    from yunshu_engine.ane.encoder_program import encoder_program
    from yunshu_engine.ane.qwen3_program import qwen3_program

    for name, (path, kind, _) in MODELS.items():
        if not Path(path).exists():
            print(name, "missing")
            return 3
        m = make(name, Path("/nonexistent-cache"), 1)
        if kind == "enc":
            ids = m.encode("q", ["doc one", "doc two"])
            mil, blob = encoder_program(
                m.ck.layers[:1], 16, m.ck.heads, pre_ln=False, eps=m.ck.eps, masked=True
            )
        else:
            ids = m.encode(["doc one", "doc two"])
            mil, blob = qwen3_program(m.layers[:1], 16, m.nh, m.nkv, m.hd, eps=m.eps)
        print(
            name,
            "ok",
            "sequences",
            [len(i) for i in ids],
            "calls",
            sm.plan_calls([len(i) for i in ids]),
            "mil_chars",
            len(mil),
            "blob_bytes_1_layer",
            len(blob),
            "weight_bytes",
            weight_bytes(m),
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    for mode in ("pilot", "one", "probe", "scan", "tap"):
        p = sub.add_parser(mode)
        p.add_argument("--cache", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--reps", type=int, default=8)
        if mode == "pilot":
            p.add_argument("--models", default="bge-base,q3-embed,q3-rerank,bge-m3")
            p.add_argument("--probe", action="store_true")
            p.add_argument(
                "--scan",
                action="store_true",
                help="per-layer device error of Qwen3-Embedding (child processes)",
            )
            p.add_argument(
                "--tap-skips",
                default="",
                help="semicolon list of skip sets for the tap children, e.g. ';rope;qknorm'",
            )
            p.add_argument(
                "--taps",
                default="",
                help="comma list of intermediate tensors to compare for layers 0 and 3",
            )
            p.add_argument(
                "--limits",
                default="",
                help="layers:per_program,... resident-size probes (fp16 and int8)",
            )
        if mode == "one":
            p.add_argument("--model", required=True)
            p.add_argument("--per-program", type=int, required=True)
            p.add_argument("--rope-tile", type=int, default=0)
        if mode == "tap":
            p.add_argument("--layer", type=int, required=True)
            p.add_argument("--tap", required=True)
            p.add_argument("--skip", default="")
        if mode == "scan":
            p.add_argument("--layer", type=int, required=True)
            p.add_argument("--cal", type=int, default=1)
            p.add_argument("--w8", type=int, default=0)
        if mode == "probe":
            p.add_argument("--layers", type=int, default=1)
            p.add_argument("--per-program", type=int, default=0)
            p.add_argument("--w8", type=int, default=0)
            p.add_argument("--skip", default="")
            p.add_argument("--rope-tile", type=int, default=0)
    sub.add_parser("dry")
    a = ap.parse_args()
    if getattr(a, "limits", None) is not None:
        a.limits = [
            tuple(int(v) for v in x.split(":")) for x in a.limits.split(",") if x
        ]
    return {
        "pilot": pilot,
        "one": one,
        "probe": probe,
        "scan": layer_scan,
        "tap": tap_scan,
        "dry": dry,
    }[a.mode](a)


if __name__ == "__main__":
    raise SystemExit(main())
