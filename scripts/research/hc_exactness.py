"""Is upstream's hyper-connection loop less exact than ours? (n-hc-stock FAILed long_prefill by 4.4 % KLD, 2026-12-24)

    hc_exactness.py --model DIR --out DIR      (under gpuq; MLX_ENABLE_TF32=0 is set here)

Everything but the 80 hyper-connections runs in exact float32 (the quality gate's teacher). The hyper-connections run in bf16 as they are served, once with our
three-dispatch kernels (``ours``) and once with upstream's chain (``stock``), over both long windows. So the KLD of each run against the teacher is the loss that
hyper-connection alone causes (``<out>/id/<variant>/<window>.npz``, judged by ``--judge``).

At some layers and spans the same inputs are also given to both and to the exact formula: ``ops.json`` has, per output, the mean and tail error and the signed bias.

What each outcome means was written down before the run (READY-83, 2026-12-24)."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MLX_ENABLE_TF32", "0")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

LAYERS = (1, 8, 16, 24, 32, 38)
HC = ("attn_hyper_connection", "mlp_hyper_connection")
OUTPUTS = ("mixed", "passthrough", "injection")


def served_copy(module):
    """The module with its own references to the bf16 arrays: widening the model later does not reach them."""
    out = copy.copy(module)
    for name in (
        "hc_norm",
        "input_mix_weight_down",
        "input_mix_weight_up",
        "block_inject_weight",
    ):
        out[name] = copy.copy(module[name])
    return out


def errors(got, exact) -> dict[str, float]:
    """Against ``exact`` (float32): rms and tail relative to the rms of the exact values, and the signed bias, plain and along the exact values."""
    import mlx.core as mx

    e = (got.astype(mx.float32) - exact).reshape(-1)
    x = exact.reshape(-1)
    rms = mx.sqrt(mx.mean(x * x))
    a = mx.sort(mx.abs(e))
    n = a.size
    return {
        "mse_rel": float(mx.mean(e * e) / (rms * rms)),
        "mean_abs_rel": float(mx.mean(a) / rms),
        "p999_rel": float(a[int(n * 0.999)] / rms),
        "max_rel": float(a[-1] / rms),
        "bias_rel": float(mx.mean(e) / rms),
        "gain": float(mx.sum(e * x) / mx.sum(x * x)),
    }


def run(model: str, out: Path) -> int:
    import mlx.core as mx
    from kldcap import capture, qplan, teacher
    from mlx_vlm import load
    from transformers import AutoTokenizer

    from yunshu_engine.arch.qwen4.family import qwen4_first_module
    from yunshu_engine.arch.qwen4.kernels import hc_prefill as hc

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(capture.tokenizer_dir(model))
    mx.set_cache_limit(4 << 30)
    net, _ = load(model)
    lm = net.language_model
    ql = qwen4_first_module("language")
    served = {
        (i, n): served_copy(getattr(layer, n))
        for i, layer in enumerate(lm.model.layers)
        for n in HC
    }
    t = object.__new__(teacher.Teacher)
    t.lm, t.attention, t.layers = (
        lm,
        [0],
        {"mlx.core.float32"},
    )  # the loop below replaces the layers' own calls
    capture.upcast_attention(t.attention)
    capture.exact_gdn(capture.detect_arch(model, decode=True))
    teacher.widen(lm)
    state: dict = dict(variant="", span=0, spans=(), ops=[], window="")
    bf, fp = mx.bfloat16, mx.float32

    def ours(module, hidden, write):
        return hc.forward(module, hidden, write)

    def stock(module, hidden, write):
        return hc._reference(module, hidden, write)

    def connect(i, name, layer, hidden, write):
        """One hyper-connection. ``hidden`` and ``write`` are rounded to bf16 first, as they are served; what it returns goes on as float32."""
        variant = state["variant"]
        exact = getattr(layer, name)
        if variant == "exact":
            return hc._reference(exact, hidden, write)
        h = hidden.astype(bf)
        w = None if write is None else tuple(x.astype(bf) for x in write)
        module = served[(i, name)]
        got = (ours if variant == "ours" else stock)(module, h, w)
        if variant == "ours" and i in LAYERS and state["span"] in state["spans"]:
            want = hc._reference(
                exact,
                h.astype(fp),
                None if w is None else tuple(x.astype(fp) for x in w),
            )
            other = stock(module, h, w)
            mx.eval(want, other, got)
            for k, o in enumerate(OUTPUTS):
                state["ops"].append(
                    dict(
                        window=state["window"],
                        span=state["span"],
                        layer=i,
                        module=name,
                        output=o,
                        written=w is not None,
                        ours=errors(got[k], want[k]),
                        stock=errors(other[k], want[k]),
                    )
                )
        return tuple(x.astype(fp) for x in got)

    def call(
        self,
        inputs,
        inputs_embeds=None,
        mask=None,
        cache=None,
        position_ids=None,
        *args,
        **kwargs,
    ):
        """``hc_prefill._prefill`` with ``connect`` in the place of its hyper-connections."""
        hidden = self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
        hidden = mx.tile(hidden, (1, 1, self.args.hc_count))
        fa_mask = ql._create_qwen4_exp_attention_mask(hidden, cache[self.fa_idx])
        ssm_mask = ql._create_qwen3_5_ssm_mask(hidden, cache[self.ssm_idx])
        write = None
        for i, (layer, c) in enumerate(zip(self.layers, cache, strict=True)):
            m = ssm_mask if layer.is_linear else fa_mask
            if "ple" in layer:
                if write is not None:
                    hidden, write = hc._hc_write(hidden, *write), None
                hidden = hidden + layer.ple(hidden, inputs, c, m)
            mixed, hidden, gate = connect(i, HC[0], layer, hidden, write)
            branch = (
                layer.linear_attn(mixed, mask=m, cache=c)
                if layer.is_linear
                else layer.self_attn(mixed, mask=m, cache=c, position_ids=position_ids)
            )
            mixed, hidden, gate = connect(i, HC[1], layer, hidden, (branch, gate))
            write = (layer.mlp(mixed), gate)
            mx.eval(hidden, *write)
            if hidden.dtype != fp or write[0].dtype != fp:
                raise RuntimeError(
                    f"layer {i}: {hidden.dtype} / {write[0].dtype}, not float32"
                )
        state["span"] += 1
        return self.hyper_connection_mixer(hc._hc_write(hidden, *write))

    ql.Qwen4ExpModel.__call__ = call
    windows = [w for w in qplan.corpus()[0] if w["group"] == "long"]
    for w in windows:
        ids = qplan.canonical(tok, w["text"])
        n = len(range(0, len(ids), teacher.SPAN))
        state["spans"] = tuple(sorted({0, 1, n // 4, n // 2, 3 * n // 4, n - 2}))
        state["window"] = w["id"]
        # the loop itself: without served hyper-connections it must give the teacher's records
        checks = (("exact", ids[: 2 * teacher.SPAN + 1]),) if w is windows[0] else ()
        for variant, tokens in (*checks, ("ours", ids), ("stock", ids)):
            state.update(variant=variant, span=0)
            t1 = time.perf_counter()
            teacher.save(out, variant, w["id"], t.record(tokens))
            print(
                json.dumps(
                    dict(
                        window=w["id"],
                        variant=variant,
                        tokens=len(tokens),
                        s=round(time.perf_counter() - t1, 1),
                    )
                ),
                flush=True,
            )
            (out / "ops.json").write_text(json.dumps(state["ops"]))
    print(
        json.dumps(
            dict(
                ok=True,
                wall_s=round(time.perf_counter() - t0, 1),
                attention=t.attention[0],
            )
        ),
        flush=True,
    )
    return 0


def served_dumps(model: str, dumps: Path) -> int:
    """What a served ``x-hc-dump`` wrote, against the exact formula on the same inputs; ours and upstream's chain in this process beside it."""
    import mlx.core as mx
    import numpy as np
    from kldcap import teacher
    from mlx_vlm import load

    from yunshu_engine.arch.qwen4.kernels import hc_prefill as hc

    net, _ = load(model)
    lm = net.language_model
    low = {
        (i, n): served_copy(getattr(lm.model.layers[i], n)) for i in LAYERS for n in HC
    }
    teacher.widen(lm)
    rows = []
    for f in sorted(dumps.glob("hc-*.npz")):
        layer, name, span = f.stem.split("-")[1:]
        z = {k: mx.array(v).view(mx.bfloat16) for k, v in np.load(f).items()}
        h = z["input"]
        want = hc._reference(
            getattr(lm.model.layers[int(layer)], name), h.astype(mx.float32), None
        )
        module = low[(int(layer), name)]
        got = {
            "served upstream": (z["mixed"], z["injection"]),
            "upstream here": hc._reference(module, h, None)[::2],
            "ours here": hc.forward(module, h, None)[::2],
        }
        mx.eval(want, got)
        same = bool(mx.array_equal(got["upstream here"][0], z["mixed"]))
        rows.append(
            dict(layer=int(layer), module=name, span=int(span), same=same)
            | {
                w: dict(mixed=errors(x[0], want[0]), injection=errors(x[1], want[2]))
                for w, x in got.items()
            }
        )
    (dumps / "served.json").write_text(json.dumps(rows))
    print(
        f"TF32={os.environ['MLX_ENABLE_TF32']}  {len(rows)} hyper-connections; upstream here equals the served one in {sum(r['same'] for r in rows)}"
    )
    mean = {}
    for o in ("mixed", "injection"):
        for w in ("ours here", "served upstream", "upstream here"):
            e = {k: np.array([r[w][o][k] for r in rows]) for k in rows[0][w][o]}
            mean[w, o] = e["mse_rel"].mean()
            print(
                f"  {o:10}{w:17} squared error {e['mse_rel'].mean():.3e}  p99.9 {e['p999_rel'].mean():.2e}  bias {e['bias_rel'].mean():+.1e}  gain {e['gain'].mean():+.1e}"
            )
    ratio = [
        r["served upstream"]["mixed"]["mse_rel"] / r["ours here"]["mixed"]["mse_rel"]
        for r in rows
    ]
    d = mean["served upstream", "mixed"] - mean["ours here", "mixed"]
    print(
        f"  served upstream over ours, mixed: median ratio {np.median(ratio):.3f}, {np.mean(np.array(ratio) > 1):.0%} above 1"
    )
    print(
        f"  predicted KLD difference on the long windows: {28.96 * d:+.6f} (served: +0.000340)"
    )
    return 0


def judge(out: Path, teacher_dir: Path) -> int:
    """CPU: the operations, and the KLD each implementation alone causes."""
    import numpy as np
    from kldcap import metrics, qjudge

    ops = json.loads((out / "ops.json").read_text())
    print(f"{len(ops)} operations; ratio = squared error of upstream over ours")
    for o in OUTPUTS:
        rows = [r for r in ops if r["output"] == o]
        for label, pick in (
            ("all", lambda r: True),
            ("no write", lambda r: not r["written"]),
            ("layers 1-16", lambda r: r["layer"] <= 16),
            ("layers 24-38", lambda r: r["layer"] >= 24),
            ("first spans", lambda r: r["span"] <= 1),
            ("later spans", lambda r: r["span"] > 1),
        ):
            got = [r for r in rows if pick(r)]
            if not got:
                continue
            m = {
                k: {v: np.array([r[v][k] for r in got]) for v in ("ours", "stock")}
                for k in got[0]["ours"]
            }
            ratio = m["mse_rel"]["stock"] / np.maximum(m["mse_rel"]["ours"], 1e-30)
            print(
                f"  {o:12}{label:14} n {len(got):4d}  squared error ours {m['mse_rel']['ours'].mean():.3e} upstream {m['mse_rel']['stock'].mean():.3e}"
                f"  ratio median {np.median(ratio):.3f} ({(ratio > 1).mean():.0%} above 1)"
                f"  p99.9 {m['p999_rel']['ours'].mean():.2e} / {m['p999_rel']['stock'].mean():.2e}"
                f"  bias {m['bias_rel']['ours'].mean():+.1e} / {m['bias_rel']['stock'].mean():+.1e}"
                f"  gain {m['gain']['ours'].mean():+.1e} / {m['gain']['stock'].mean():+.1e}"
            )
    ref = qjudge.load_ref(teacher_dir)
    for f in sorted((out / "id" / "exact").glob("*.npz")):
        rec = qjudge.load_path(out.parent, "id", "exact")[f.stem]
        k = qjudge.scores(ref, {f.stem: rec}).kld
        print(
            f"loop check {f.stem}: KLD of the exact loop against the teacher mean {k.mean():.2e} max {k.max():.2e}"
        )
    arms = {v: qjudge.load_path(out.parent, "id", v) for v in ("ours", "stock")}
    s = {v: qjudge.scores(ref, r) for v, r in arms.items()}
    for w in sorted(arms["ours"]):
        k = {
            v: float(qjudge.scores(ref, {w: r[w]}).kld.mean()) for v, r in arms.items()
        }
        print(
            f"  {w}: KLD caused by the hyper-connections alone: ours {k['ours']:.6f}  upstream {k['stock']:.6f}  difference {k['stock'] - k['ours']:+.6f}"
        )
    d = s["stock"].kld - s["ours"].kld
    cells = qjudge.compare_scores(s["ours"], s["stock"])["cells"]["kld"]
    print(
        f"both windows: ours {s['ours'].kld.mean():.6f}  upstream {s['stock'].kld.mean():.6f}  difference {d.mean():+.6f} (error {cells['se']:.6f}, t {cells['t']:.2f})"
    )
    print("served: n-hc-stock lay +0.000340 above the base on long_prefill")
    assert metrics
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model")
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--judge",
        type=Path,
        help="the teacher's directory: read the finished run, no GPU",
    )
    p.add_argument("--dumps", type=Path, help="score what a served x-hc-dump wrote")
    a = p.parse_args()
    if a.dumps:
        return served_dumps(a.model, a.dumps)
    return judge(a.out, a.judge) if a.judge else run(a.model, a.out)


if __name__ == "__main__":
    sys.exit(main())
