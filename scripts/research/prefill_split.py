"""Synchronous per-category cold-prefill timing of Qwen4 inside the real process (GPU; submit through gpuq).

    ours : python prefill_split.py ours  --model DIR --out OUT.json [--tokens 8192 32768] [--ids-out IDS.json]
    omlx : python prefill_split.py omlx  --model DIR --out OUT.json --omlx-src DIR --ids-file IDS.json

Every attention / HC / MoE / PLE call is wrapped with ``mx.eval`` before and after plus ``perf_counter`` (the inputs are evaluated first so
an op is never charged with its producer). Categories (same grouping in both engines, per span of the prompt and per layer): ``gdn``
(Gated DeltaNet mixer), ``qsa`` (sparse attention mixer), ``moe`` (router + experts + shared expert [+ combine in oMLX]), ``hc`` (every
hyper-connection call: residual write, stream norm, down / up projection, inject gates), ``ple``. Also recorded per layer: the active memory
retained after the layer against the span start, and the bytes the layer's own cache grew, so a retained-but-uncached remainder shows.
``ours`` first runs each prompt unwrapped (served TTFT, peak memory), then wrapped. ``omlx`` replays the token ids and span boundaries ``ours``
recorded. Exits nonzero if a category count does not match the model (a wrapper that never engaged would make the table meaningless).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import statistics
import sys
import threading
import time
from pathlib import Path

CATS = ("gdn", "qsa", "moe", "hc", "ple")
GIB = 2**30


class Recorder:
    """Per-op records ``(span, layer, cat, ms, peak_gib)`` and per-layer retention ``(span, layer, active_gib, cache_gib)``."""

    def __init__(self) -> None:
        self.ops: list[tuple[int, int, str, float, float]] = []
        self.layers: list[tuple[int, int, float, float]] = []
        self.span = -1
        self.layer = 0
        self.span_tokens: list[int] = []
        self.sub: list[
            tuple[int, str, float]
        ] = []  # (span, GDN sub-op, ms), only with --gdn-sub

    def new_span(self, tokens: int) -> None:
        self.span += 1
        self.layer = 0
        self.span_tokens.append(tokens)

    def op(self, cat: str, ms: float, peak_gib: float) -> None:
        self.ops.append((self.span, self.layer, cat, ms, peak_gib))

    def end_layer(self, active_gib: float, cache_gib: float) -> None:
        self.layers.append((self.span, self.layer, active_gib, cache_gib))
        self.layer += 1


def summarize(rec: Recorder, layer_types: list[bool] | None = None) -> dict:
    """Per-category ms summed over layers, per span (mean over spans, and for the span index list), counts per span, and retention."""
    spans = sorted({o[0] for o in rec.ops})
    per_span: dict[int, dict[str, float]] = {s: dict.fromkeys(CATS, 0.0) for s in spans}
    counts: dict[int, dict[str, int]] = {s: dict.fromkeys(CATS, 0) for s in spans}
    peak: dict[str, float] = dict.fromkeys(CATS, 0.0)
    for s, _, cat, ms, pk in rec.ops:
        per_span[s][cat] += ms
        counts[s][cat] += 1
        peak[cat] = max(peak[cat], pk)
    total = {s: sum(v.values()) for s, v in per_span.items()}
    mean = {
        c: statistics.fmean(per_span[s][c] for s in spans) if spans else 0.0
        for c in CATS
    }
    layers: dict[int, list[dict]] = {}
    prev_active: dict[int, float] = {}
    prev_cache: dict[int, float] = {}
    for s, layer, active, cache in rec.layers:
        layers.setdefault(s, []).append(
            {
                "layer": layer,
                "retained_gib": round(active - prev_active.get(s, 0.0), 4),
                "cache_gib": round(cache - prev_cache.get(s, 0.0), 4),
                "active_gib": round(active, 3),
            }
        )
        prev_active[s], prev_cache[s] = active, cache
    return {
        "span_tokens": rec.span_tokens,
        "per_span_ms": {
            str(s): {c: round(v, 1) for c, v in d.items()} for s, d in per_span.items()
        },
        "span_total_ms": {str(s): round(v, 1) for s, v in total.items()},
        "mean_ms_per_span": {c: round(v, 1) for c, v in mean.items()},
        "counts_first_span": counts[spans[0]] if spans else {},
        "max_op_peak_gib": {c: round(v, 3) for c, v in peak.items()},
        "layers": {str(s): v for s, v in layers.items()},
    }


def summarize_sub(rec: Recorder) -> dict[str, dict[str, float]]:
    """GDN sub-op ms per span: ``{span: {name: ms}}`` (summed over layers)."""
    out: dict[str, dict[str, float]] = {}
    for s, name, ms in rec.sub:
        d = out.setdefault(str(s), {})
        d[name] = round(d.get(name, 0.0) + ms, 1)
    return out


def expected_counts(n_linear: int, n_full: int, n_ple: int) -> dict[str, int]:
    """Wrapped calls per span. ``hc`` is the minimum: oMLX makes 2 HC calls per layer, ours 4 (norm + project, twice)."""
    return {
        "gdn": n_linear,
        "qsa": n_full,
        "moe": n_linear + n_full,
        "hc": 2 * (n_linear + n_full),
        "ple": n_ple,
    }


def check_counts(
    got: dict[str, int], want: dict[str, int], hc_extra_ok: bool = True
) -> list[str]:
    """Differences between the wrapped-call counts of a span and the model's layer counts (hc may exceed: PLE re-norms, extra projections)."""
    bad = []
    for cat, n in want.items():
        g = got.get(cat, 0)
        if g != n and not (cat == "hc" and hc_extra_ok and g >= n):
            bad.append(f"{cat}: got {g} want {n}")
    return bad


# ---------------------------------------------------------------- GPU side (imports mlx lazily)
def _arrays(obj) -> list:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    try:
        return [x for _, x in tree_flatten(obj) if isinstance(x, mx.array)]
    except Exception:  # noqa: BLE001 - an exotic argument: skip it, the op stays timed
        return [obj] if isinstance(obj, mx.array) else []


def timed(fn, cat: str, rec: Recorder):
    import mlx.core as mx

    def wrapped(*a, **k):
        mx.eval(_arrays((a, k)))
        base = mx.get_active_memory()
        mx.reset_peak_memory()
        t = time.perf_counter()
        out = fn(*a, **k)
        mx.eval(_arrays(out))
        ms = (time.perf_counter() - t) * 1e3
        rec.op(cat, ms, (mx.get_peak_memory() - base) / GIB)
        return out

    return wrapped


def cache_gib(cache) -> float:
    total = 0
    for c in cache or []:
        with contextlib.suppress(Exception):
            total += sum(x.nbytes for x in _arrays(c.state))
    return total / GIB


def tokens_for(tok, words: list[str], n_tokens: int, seed: int) -> str:
    import random

    rnd = random.Random(seed)
    text = ""
    k = int(n_tokens / 2.2)
    while True:
        text = " ".join(rnd.choice(words) for _ in range(k))
        got = len(tok.encode(text))
        if got >= n_tokens - 40:
            return text
        k = int(k * n_tokens / max(got, 1)) + 8


def install_gdn_sub(rec: Recorder, state: dict) -> None:
    """Time the GDN layer's inner ops (fused conv, q/k norm, gated-delta update) separately; the projections and output norm are the
    remainder of the ``gdn`` category. Only inside a wrapped span."""
    from mlx_vlm.models.qwen3_5 import language as q35

    from yunshu_engine.blocks import gdn_split
    from yunshu_engine.kernels import gdn_prefill

    def wrap(owner, attr, name):
        orig = getattr(owner, attr)

        def call(*a, **k):
            if not state["on"]:
                return orig(*a, **k)

            class _R:
                @staticmethod
                def op(_cat, ms, _pk):
                    rec.sub.append((rec.span, name, ms))

            return timed(orig, name, _R)(*a, **k)

        setattr(owner, attr, call)

    wrap(gdn_prefill, "fused_conv_silu", "conv")
    wrap(gdn_split, "normalize_qk", "qk_norm")
    wrap(q35, "gated_delta_update", "gate+recurrence")


def install_wrappers(lang, moe_cls, rec: Recorder, state: dict) -> None:
    """Wrap the model module's mixer / HC / PLE / MoE classes and its model call (span start). A layer ends when its MoE call returns."""
    import mlx.core as mx

    def wrap_cls(cls, cat):
        orig = cls.__call__

        def call(self, *a, **k):
            if not state["on"]:
                return orig(self, *a, **k)
            return timed(lambda *x, **y: orig(self, *x, **y), cat, rec)(*a, **k)

        cls.__call__ = call

    # the classes the layers actually have (a split-prefill hook may swap a layer's class for a subclass)
    layers = state["model"].layers
    seen: set = set()
    for layer in layers:
        mods = [(layer.attn_hyper_connection, "hc"), (layer.mlp_hyper_connection, "hc")]
        mods.append(
            (layer.linear_attn, "gdn") if layer.is_linear else (layer.self_attn, "qsa")
        )
        if "ple" in layer:
            mods.append((layer["ple"], "ple"))
        for mod, cat in mods:
            if type(mod) not in seen:
                seen.add(type(mod))
                wrap_cls(type(mod), cat)
    if state.get("engine") == "ours":
        # the fused prefill loop calls its own HC function instead of the modules
        from yunshu_engine.arch.qwen4.kernels import hc_prefill

        orig_forward = hc_prefill.forward

        def forward(*a, **k):
            if not state["on"]:
                return orig_forward(*a, **k)
            return timed(orig_forward, "hc", rec)(*a, **k)

        hc_prefill.forward = forward
    orig_moe = moe_cls.__call__

    def moe_call(self, *a, **k):
        if not state["on"]:
            return orig_moe(self, *a, **k)
        out = timed(lambda *x, **y: orig_moe(self, *x, **y), "moe", rec)(*a, **k)
        mx.eval(_arrays(state["cache"]))
        rec.end_layer(
            mx.get_active_memory() / GIB - state["span_active"],
            cache_gib(state["cache"]) - state["span_cache"],
        )
        return out

    moe_cls.__call__ = moe_call
    model_cls = type(state["model"])
    orig_model = model_cls.__call__

    def model_call(self, inputs, inputs_embeds=None, mask=None, cache=None, *a, **k):
        if state["on"] and inputs is not None and inputs.shape[-1] > 1:
            mx.eval(_arrays(inputs))
            mx.synchronize()
            state["ids"].extend(int(x) for x in inputs.reshape(-1).tolist())
            rec.new_span(int(inputs.shape[-1]))
            state["cache"] = cache
            state["span_active"] = mx.get_active_memory() / GIB
            state["span_cache"] = cache_gib(cache)
        return orig_model(self, inputs, inputs_embeds, mask, cache, *a, **k)

    model_cls.__call__ = model_call


async def run_ours(args) -> dict:
    import sys as _sys

    import mlx.core as mx

    from yunshu_engine import settings
    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig
    from yunshu_verify.refequiv import worker

    settings.set_override("YUNSHU_DRAFT", "off")
    settings.set_override("YUNSHU_APC_MEMORY_GB", 1.0)
    settings.set_override("YUNSHU_APC_DISK", False)
    engine = Engine(str(args.model), EngineConfig(prefill_step_size=2048))
    await engine.start()
    tok = worker.tokenizer_of(engine)
    words = Path("/usr/share/dict/words").read_text().split()
    lm = engine._model.language_model
    lang = _sys.modules[type(lm).__module__]
    layers = lm.model.layers
    n_lin = sum(1 for lyr in layers if lyr.is_linear)
    n_ple = sum(1 for lyr in layers if "ple" in lyr)
    want = expected_counts(n_lin, len(layers) - n_lin, n_ple)
    rec = Recorder()
    state = {
        "on": False,
        "ids": [],
        "cache": None,
        "span_active": 0.0,
        "span_cache": 0.0,
        "model": lm.model,
        "engine": "ours",
    }
    install_wrappers(lang, lang.Qwen4ExpSparseMoeBlock, rec, state)
    if args.gdn_sub:
        install_gdn_sub(rec, state)
    results: dict = {"want_counts": want, "module": lang.__name__, "sizes": {}}
    # GDN recurrence engagement: the setting as read, and how many prompt calls reached the chunked MLX kernel
    from yunshu_engine.kernels import gdn_prefill as _gp

    gdn_calls = [0]
    _fast = mx.fast
    _orig_gdu = _fast.gated_delta_update

    def _count_gdu(*a, **k):
        gdn_calls[0] += 1
        return _orig_gdu(*a, **k)

    _fast.gated_delta_update = _count_gdu
    results["gdn"] = {
        "setting": settings.get("YUNSHU_PREFILL_GDN"),
        "state_chunked": _gp._STATE.get("chunked"),
        "fast_calls": gdn_calls,
    }

    async def one(text: str) -> float:
        t = time.perf_counter()
        msgs = [{"role": "user", "content": text + "\nSummarize."}]
        async for _ in engine.generate_stream(
            messages=msgs, max_tokens=1, temperature=0, enable_thinking=False
        ):
            pass
        return time.perf_counter() - t

    await one(tokens_for(tok, words, 3000, 1))  # compile / warm
    for n in args.tokens:
        text = tokens_for(tok, words, n, n)
        mx.reset_peak_memory()
        base = mx.get_active_memory()
        state["on"] = False
        trace: list = []
        stop = threading.Event()

        def sample() -> None:
            t0 = time.perf_counter()
            while not stop.is_set():
                trace.append(
                    (
                        round(time.perf_counter() - t0, 3),
                        round((mx.get_active_memory() - base) / GIB, 2),
                        round((mx.get_peak_memory() - base) / GIB, 2),
                    )
                )
                time.sleep(0.02)

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        served = await one(text)
        stop.set()
        sampler.join()
        peak = (mx.get_peak_memory() - base) / GIB
        rec.ops.clear()
        rec.layers.clear()
        rec.span = -1
        rec.span_tokens = []
        state["ids"] = []
        state["on"] = True
        wrapped = await one(
            "[run 2] " + text
        )  # a changed head keeps this run off the prefix-cache entry the unwrapped one left
        state["on"] = False
        summ = summarize(rec)
        if args.gdn_sub:
            summ["gdn_sub_ms"] = summarize_sub(rec)
            rec.sub.clear()
        bad = check_counts(summ["counts_first_span"], want)
        results["sizes"][str(n)] = {
            "prompt_tokens": len(state["ids"]),
            "served_ttft_s": round(served, 3),
            "served_peak_above_base_gib": round(peak, 2),
            "served_memory_trace": trace[:: max(1, len(trace) // 150)],
            "wrapped_total_s": round(wrapped, 3),
            "summary": summ,
            "count_problems": bad,
            "ids": state["ids"],
        }
        print(
            n,
            "served",
            round(served, 2),
            "wrapped",
            round(wrapped, 2),
            summ["mean_ms_per_span"],
            bad,
            flush=True,
        )
        if bad:
            results["failed"] = True
            break
    return results


def run_omlx(args) -> dict:
    import importlib

    import mlx.core as mx

    sys.path.insert(0, str(args.omlx_src))
    from types import SimpleNamespace

    from mlx_vlm.utils import load as vlm_load
    from omlx.engine.vlm import _force_qwen4_exp_sanitize_on_load
    from omlx.utils.model_loading import maybe_apply_pre_load_patches

    sys.path.insert(0, str(Path(__file__).parent))
    od = importlib.import_module("omlx_inproc_decode")
    st = SimpleNamespace(
        mtp_enabled=False,
        vlm_mtp_enabled=False,
        dflash_enabled=False,
        moe_expert_offload_enabled=False,
        moe_expert_offload_resident_fraction=0.25,
        qwen4_ple_ssd_offload=False,
        trust_remote_code=True,
    )
    maybe_apply_pre_load_patches(str(args.model), model_settings=st, for_vlm=True)
    with _force_qwen4_exp_sanitize_on_load(args.model):
        model, _proc = vlm_load(str(args.model), trust_remote_code=True, lazy=True)
    mx.eval(model.parameters())
    applied = od.install_runtime_patches(model, with_moe=True)
    lm = model.language_model
    lang = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
    layers = lm.model.layers
    n_lin = sum(1 for lyr in layers if lyr.is_linear)
    n_ple = sum(1 for lyr in layers if "ple" in lyr)
    want = expected_counts(n_lin, len(layers) - n_lin, n_ple)
    rec = Recorder()
    state = {
        "cache": None,
        "span_active": 0.0,
        "span_cache": 0.0,
        "on": False,
        "ids": [],
        "model": lm.model,
    }
    install_wrappers(lang, type(layers[0].mlp), rec, state)
    data = json.loads(args.ids_file.read_text())
    results: dict = {
        "want_counts": want,
        "patches": {k: str(v) for k, v in applied.items()},
        "sizes": {},
    }

    def prefill(ids: list[int], lens: list[int]) -> float:
        cache = lm.make_cache()
        state["cache"] = cache
        mx.synchronize()
        t = time.perf_counter()
        pos = 0
        for n in lens:
            chunk = mx.array(ids[pos : pos + n], dtype=mx.int32)[None]
            pos += n
            if state["on"]:
                rec.new_span(n)
                state["span_active"] = mx.get_active_memory() / GIB
                state["span_cache"] = cache_gib(cache)
            out = lm(chunk, cache=cache, logits_to_keep=1)
            lg = out.logits if hasattr(out, "logits") else out
            state["logits_rows"] = int(lg.shape[1])
            mx.eval(lg[:, -1], _arrays([c.state for c in cache]))
        return time.perf_counter() - t

    warm = data["sizes"][str(args.tokens[0])]
    prefill(warm["ids"][:3000], [2048, 952])
    for n in args.tokens:
        rec_in = data["sizes"][str(n)]
        ids = rec_in["ids"]
        lens = rec_in["summary"]["span_tokens"]
        mx.reset_peak_memory()
        base = mx.get_active_memory()
        state["on"] = False
        served = prefill(ids, lens)
        peak = (mx.get_peak_memory() - base) / GIB
        rec.ops.clear()
        rec.layers.clear()
        rec.span = -1
        rec.span_tokens = []
        state["on"] = True
        wrapped = prefill(ids, lens)
        state["on"] = False
        summ = summarize(rec)
        bad = check_counts(summ["counts_first_span"], want)
        results["sizes"][str(n)] = {
            "prompt_tokens": len(ids),
            "served_prefill_s": round(served, 3),
            "served_peak_above_base_gib": round(peak, 2),
            "wrapped_total_s": round(wrapped, 3),
            "summary": summ,
            "count_problems": bad,
            "logits_rows": state.get("logits_rows"),
        }
        print(
            n,
            "served",
            round(served, 2),
            "wrapped",
            round(wrapped, 2),
            summ["mean_ms_per_span"],
            bad,
            flush=True,
        )
        if bad:
            results["failed"] = True
            break
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", choices=["ours", "omlx"])
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tokens", type=int, nargs="+", default=[8192, 32768])
    ap.add_argument(
        "--gdn-sub",
        action="store_true",
        help="ours: split the gdn category into conv / qk_norm / gate+recurrence",
    )
    ap.add_argument("--omlx-src", type=Path)
    ap.add_argument("--ids-file", type=Path)
    args = ap.parse_args()
    if args.engine == "ours":
        res = asyncio.run(run_ours(args))
    else:
        if not (args.omlx_src and args.ids_file):
            ap.error("omlx needs --omlx-src and --ids-file")
        res = run_omlx(args)
    args.out.write_text(json.dumps(res))
    if res.get("failed"):
        print("FAIL: category counts do not match the model", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
