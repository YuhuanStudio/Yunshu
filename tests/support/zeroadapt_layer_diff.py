"""Which layer application first differs between the engine and stock mlx-vlm on the same prompt?

    python -m tests.support.zeroadapt_layer_diff DIR [--text "hello there"] [--tol 1e-3]

Serves DIR through the real gateway, wraps every decoder layer of the engine's language model with a recorder, sends one short request, then
does the same on a separately loaded stock mlx-vlm model with the prompt text the engine rendered, and compares the recorded layer outputs
in call order (a looped model calls a layer once per application). Prints the first application whose output differs by more than ``tol`` (max
abs difference, relative to the output's own scale), with its layer index, call number, shapes and both scales. Debugging aid for a
``reference`` census failure: the first diverging step of that cell says the prefill differs, this says where."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


def _tap(
    model: Any, store: list, extras: dict | None = None, signatures: dict | None = None
) -> int:
    extras = {} if extras is None else extras
    signatures = {} if signatures is None else signatures
    import mlx.nn as nn

    class Tap(nn.Module):
        def __init__(self, inner: Any, index: int):
            super().__init__()
            object.__setattr__(self, "_inner", inner)
            object.__setattr__(self, "_index", index)
            object.__setattr__(self, "_calls", 0)

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            out = self.__dict__["_inner"](*args, **kwargs)
            first = out[0] if isinstance(out, tuple) else out
            calls = self.__dict__["_calls"]
            import mlx.core as mx
            import numpy as np

            # materialized here, on the thread and stream that computed it (the CPU stream of one thread does not exist in another)
            # e.g. a sparse-attention top-k
            extra = (
                out[1]
                if isinstance(out, tuple) and len(out) > 1 and hasattr(out[1], "shape")
                else None
            )
            store.append(
                (self.__dict__["_index"], calls, np.asarray(first.astype(mx.float32)))
            )
            extras[(self.__dict__["_index"], calls)] = (
                None if extra is None else np.asarray(extra)
            )
            sig = []
            # the mask, the cache and the keywords
            for label, a in [
                (f"arg{j}", v) for j, v in enumerate(args[1:3], start=1)
            ] + list(kwargs.items()):
                if isinstance(a, str):
                    sig.append(f"{label}={a!r}")
                    continue
                if a is None:
                    sig.append(f"{label}=None")
                    continue
                if hasattr(a, "dtype"):
                    sig.append(
                        f"{label}=array{tuple(a.shape)}{a.dtype}"
                        + (
                            f" sum={float(a.astype(mx.float32).sum()):.4f}"
                            if a.size <= 4096
                            else ""
                        )
                    )
                    continue
                sig.append(f"{label}:")
                parts = a if isinstance(a, (list, tuple)) else getattr(a, "caches", [a])
                for c in parts:
                    keys = getattr(c, "keys", None)
                    sig.append(
                        f"{type(c).__name__}(offset={getattr(c, 'offset', None)}, keys={tuple(keys.shape) if keys is not None else None})"
                        if not hasattr(c, "dtype")
                        else f"array{tuple(c.shape)}{c.dtype}"
                    )
            signatures[(self.__dict__["_index"], calls)] = " ".join(sig)
            if args and hasattr(args[0], "shape"):
                signatures[(self.__dict__["_index"], calls, "input")] = np.asarray(
                    args[0].astype(mx.float32)
                )
            object.__setattr__(self, "_calls", calls + 1)
            return out

        def __getattr__(self, name: str) -> Any:
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.__dict__["_inner"], name)

    body = model.model if hasattr(model, "model") else model
    layers = body.layers
    for i, layer in enumerate(layers):
        layers[i] = Tap(layer, i)
    return len(layers)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--text", default="hello there")
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument(
        "--no-apc",
        action="store_true",
        help="serve with the prefix cache off (does a checkpoint snapshot touch the live cache?)",
    )
    ap.add_argument(
        "--tokens",
        type=int,
        default=1,
        help="generated tokens (2+ records the decode step's layer outputs too)",
    )
    a = ap.parse_args()
    import mlx.core as mx
    import numpy as np

    from tests.support import zeroadapt_reference as ref
    from tests.support.cpu_serve import serve

    out = Path(a.dir)
    if not out.exists():  # an architecture name: build its census tiny first
        import tempfile

        from tests.support import zeroadapt_census as census

        out = (
            Path(
                tempfile.mkdtemp(
                    prefix=f"zeroadapt-layerdiff-{a.dir.replace('@', '-')}-"
                )
            )
            / a.dir.partition("@")[0]
        )
        spec, _, quant = a.dir.partition("@")
        why = census.build(spec, out, quant or None)
        if why is not None:
            raise SystemExit(f"cannot build a tiny {a.dir}: {why}")
    from mlx.utils import tree_flatten

    engine_store: list = []
    engine_extra: dict = {}
    engine_sig: dict = {}
    stock_sig: dict = {}
    stock_extra: dict = {}
    stock_store: list = []
    messages = [{"role": "user", "content": a.text}]
    env = {"YUNSHU_APC_DISK": 0, "YUNSHU_APC_MEMORY_GB": 0} if a.no_apc else {}
    spy: list = []
    which = "engine"
    # a sparse-attention indexer: record what its top-k selection is handed and returns, for each side
    try:
        from mlx_vlm.models.hy_v4 import indexer as _ix

        _orig = _ix._partition_scores

        def _orig_plain(q, k, weights, mask, top_k, masked):
            scores = (
                mx.maximum(q @ k.swapaxes(-1, -2), 0)
                * weights.swapaxes(-1, -2)[..., None]
            ).sum(axis=1, keepdims=True)
            if masked:
                scores = mx.where(mask, scores, -float("inf"))
            return mx.argpartition(scores, kth=-top_k, axis=-1)

        def _spied(top_k, masked):
            fn = _orig(top_k, masked)

            def run(q, k, weights, mask=None):
                res = fn(q, k, weights, mask)
                mx.eval(res)
                # the same compiled graph, the same arrays, once more
                again = fn(q, k, weights, mask)
                direct = _orig_plain(q, k, weights, mask, top_k, masked)
                mx.eval(again, direct)
                if k.shape[2] == 56:
                    print(
                        f"  [spy {which} k={tuple(k.shape)} masked={masked} top_k={top_k}] compiled last2 {np.asarray(res).reshape(-1)[-2:].tolist()} again {np.asarray(again).reshape(-1)[-2:].tolist()} uncompiled {np.asarray(direct).reshape(-1)[-2:].tolist()}"
                    )
                scores = (
                    mx.maximum(q @ k.swapaxes(-1, -2), 0)
                    * weights.swapaxes(-1, -2)[..., None]
                )
                spy.append(
                    (
                        which,
                        tuple(k.shape),
                        np.asarray(scores.sum(axis=1).astype(mx.float32)),
                        np.asarray(res),
                        np.asarray(q.astype(mx.float32)),
                        np.asarray(k.astype(mx.float32)),
                        np.asarray(weights.astype(mx.float32)),
                    )
                )
                return res

            return run

        _ix._partition_scores = _spied
    except ImportError:
        pass
    with serve(out, **env) as (client, engine):
        lm = (
            engine._model.language_model
            if hasattr(engine._model, "language_model")
            else engine._model
        )
        n_layers = _tap(lm, engine_store, engine_extra, engine_sig)
        lm_params = [{k: mx.array(v) for k, v in tree_flatten(lm.parameters())}]
        r = client.post("/apply-template", json={"messages": messages})
        rendered = r.json()["prompt"]
        chat = client.post(
            "/v1/chat/completions",
            json={
                "model": "x",
                "messages": messages,
                "max_tokens": a.tokens,
                "temperature": 0,
            },
        )
        assert chat.status_code == 200, chat.text[:200]
        text_mode = bool(getattr(engine, "_text_mode", False))
    which = "stock"
    ref._device_info_for_cpu(mx)
    if text_mode:  # served through mlx-lm's classes: that library is the reference
        from mlx_lm import load as lm_load
        from mlx_lm import stream_generate as lm_stream

        def load(path):
            return lm_load(path)

        def stream_generate(
            model,
            processor,
            prompt,
            max_tokens,
            temperature=0.0,
            prefill_step_size=2048,
        ):
            return lm_stream(
                model,
                processor,
                prompt,
                max_tokens=max_tokens,
                prefill_step_size=prefill_step_size,
            )
    else:
        from mlx_vlm import load, stream_generate

    model, processor = load(str(out))
    slm = model.language_model if hasattr(model, "language_model") else model
    _tap(slm, stock_store, stock_extra, stock_sig)
    for _ in stream_generate(
        model, processor, rendered, max_tokens=a.tokens, temperature=0.0
    ):
        pass

    def _describe(module) -> str:
        """Class and scalar / small-array attributes of the layer-0 attention module and its rope: what a parameter diff does not see."""
        att = getattr(getattr(module, "_inner", module), "self_attn", None)
        if att is None:
            return "no self_attn"
        out = []
        for owner, label in ((att, "attn"), (getattr(att, "rope", None), "rope")):
            if owner is None:
                continue
            attrs = {}
            for k, v in vars(owner).items():
                if isinstance(v, (int, float, bool, str)) or (
                    hasattr(v, "shape") and v.size <= 8
                ):
                    attrs[k] = v if not hasattr(v, "tolist") else v.tolist()
            out.append(f"{label} {type(owner).__name__} {attrs}")
        return "; ".join(out)

    body_e = lm.model if hasattr(lm, "model") else lm
    body_s = slm.model if hasattr(slm, "model") else slm
    print("layer 0 engine:", _describe(body_e.layers[0]))
    print("layer 0 stock: ", _describe(body_s.layers[0]))
    from mlx.utils import tree_flatten

    eparams = {k: v for k, v in tree_flatten(lm_params[0])}
    sparams = {k: v for k, v in tree_flatten(slm.parameters())}
    bad = []
    for k in sorted(set(eparams) | set(sparams)):
        if k not in eparams or k not in sparams:
            bad.append(f"{k}: only in {'stock' if k not in eparams else 'engine'}")
        elif (
            eparams[k].dtype != sparams[k].dtype or eparams[k].shape != sparams[k].shape
        ):
            bad.append(
                f"{k}: engine {eparams[k].dtype}{tuple(eparams[k].shape)} stock {sparams[k].dtype}{tuple(sparams[k].shape)}"
            )
        else:
            d = (
                float(
                    np.abs(
                        np.asarray(eparams[k].astype(mx.float32))
                        - np.asarray(sparams[k].astype(mx.float32))
                    ).max()
                )
                if eparams[k].size
                else 0.0
            )
            if d:
                bad.append(f"{k}: values differ by {d:.3e}")
    print(
        f"parameters engine vs stock: {len(bad)} differ"
        + "".join(f"\n  {b}" for b in bad[:12])
    )
    # stock against itself with another prefill chunk: how much of a difference is the model's own sensitivity (a top-k selection that flips
    # on rounding, say), not the engine's?
    stock2_store: list = []
    model2, processor2 = load(str(out))
    _tap(
        model2.language_model if hasattr(model2, "language_model") else model2,
        stock2_store,
    )
    for _ in stream_generate(
        model2,
        processor2,
        rendered,
        max_tokens=a.tokens,
        temperature=0.0,
        prefill_step_size=8,
    ):
        pass
    tail = n_layers * max(1, a.tokens - 1)
    worst = 0.0
    for (_i, _c, x), (_j, _d, y) in zip(
        stock_store[-tail:], stock2_store[-tail:], strict=False
    ):
        if x.shape == y.shape:
            worst = max(
                worst, float(np.abs(x - y).max()) / max(float(np.abs(x).max()), 1e-6)
            )
    print(
        f"stock vs stock with prefill chunk 8 (decode tail, {tail} records): worst relative max diff {worst:.5f}"
    )
    for side in ("engine", "stock"):
        calls = [x for x in spy if x[0] == side]
        for n, (_w, kshape, sc, res, *_rest) in enumerate(calls):
            if kshape[2] == 56:
                flat = sc.reshape(-1)
                top = sorted(flat.tolist(), reverse=True)[:6]
                if n in (23, 7):
                    order = res.reshape(-1).tolist()
                    # 0 = the best position
                    ranks = [int((flat > flat[i]).sum()) for i in order]
                    print(
                        f"  indexer call {n} {side}: output order {order} ranks of those positions {ranks}"
                    )
                print(
                    f"  indexer call {n} {side}: k {kshape} top scores {[round(v, 6) for v in top]} chose {sorted(res.reshape(-1)[-2:].tolist())} correct {sorted(np.argsort(-flat)[:2].tolist())} equal-to-top count {int((flat == flat.max()).sum())}"
                )
    for side in ("engine", "stock"):
        print(
            f"  indexer k lengths in call order, {side}: {[x[1][2] for x in spy if x[0] == side]}"
        )
    e57 = [x for x in spy if x[0] == "engine" and x[1][2] == 56]
    s57 = [x for x in spy if x[0] == "stock" and x[1][2] == 56]
    if len(e57) >= 2 and len(s57) >= 2:
        for name, ei_, si_ in (
            ("q", 4, 4),
            ("k (the indexer cache's keys)", 5, 5),
            ("weights", 6, 6),
        ):
            a_, b_ = e57[1][ei_], s57[1][si_]
            print(
                f"  layer 1 indexer, decode call 3 (k length 56): {name} max abs diff {float(np.abs(a_ - b_).max()) if a_.shape == b_.shape else 'shapes ' + str((a_.shape, b_.shape))}"
            )
        ke, ks = e57[1][5], s57[1][5]
        if ke.shape == ks.shape:
            per_pos = np.abs(ke - ks).reshape(ke.shape[-2], -1).max(axis=-1)
            print(
                f"  indexer keys differing positions: {np.nonzero(per_pos)[0].tolist()[:20]}"
            )
    print(
        f"layers {n_layers}; recorded applications: engine {len(engine_store)} stock {len(stock_store)}; prompt {rendered[:80]!r}"
    )
    for k, ((ei, ec, eo), (si, sc, so)) in enumerate(
        zip(engine_store, stock_store, strict=False)
    ):
        if (ei, ec) != (si, sc):
            print(
                f"call order differs at record {k}: engine layer {ei}#{ec} stock layer {si}#{sc}"
            )
            return 1
        if tuple(eo.shape) != tuple(so.shape):
            print(
                f"record {k} layer {ei}#{ec}: shapes differ engine {tuple(eo.shape)} stock {tuple(so.shape)} (a different span split)"
            )
            continue
        e, s = eo, so
        scale = max(float(np.abs(s).max()), 1e-6)
        diff = float(np.abs(e - s).max()) / scale
        print(f"  record {k} layer {ei}#{ec}: relative max diff {diff:.2e}")
        if diff > a.tol:
            print(
                f"FIRST DIVERGENCE record {k}: layer {ei} application {ec}: relative max diff {diff:.5f} (scale engine {float(np.abs(e).max()):.4f} stock {scale:.4f}), shape {tuple(eo.shape)}"
            )
            ie, is_ = (
                engine_sig.get((ei, ec, "input")),
                stock_sig.get((si, sc, "input")),
            )
            if ie is not None and is_ is not None and ie.shape == is_.shape:
                print(
                    f"  layer INPUT relative max diff {float(np.abs(ie - is_).max()) / max(float(np.abs(is_).max()), 1e-6):.3e} (scale engine {float(np.abs(ie).max()):.4f} stock {float(np.abs(is_).max()):.4f})"
                )
            print(
                f"  what the layer was handed: engine {engine_sig.get((ei, ec))} | stock {stock_sig.get((si, sc))}"
            )
            ee, se = engine_extra.get((ei, ec)), stock_extra.get((si, sc))
            if ee is not None and se is not None:
                print(
                    f"  second output (top-k indices) engine {np.sort(ee.reshape(-1))[:16].tolist()} stock {np.sort(se.reshape(-1))[:16].tolist()} shapes {ee.shape} {se.shape}"
                )
            return 1
    print("every recorded layer application agrees within tolerance")
    return 0


if __name__ == "__main__":
    mx_cpu = False
    if "--cpu" in sys.argv:
        sys.argv.remove("--cpu")
        mx_cpu = True
    if mx_cpu:
        import mlx.core as mx

        mx.set_default_device(mx.cpu)
    sys.exit(main())
