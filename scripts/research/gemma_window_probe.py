"""Per-layer / per-policy timing of a Gemma-4 prompt span: why does the bounded prefill window slow it down?

usage: gemma_window_probe.py MODEL OUT.json
Runs 8192 tokens as 4 spans of 2048 through the language model under several submission policies (fresh cache each) and
records total seconds, plus for the per-layer-sync policy the seconds each layer took.  Exits nonzero when a run fails.
"""

from __future__ import annotations

import json
import statistics
import sys
import time


def summarize(times: list[float]) -> dict:
    return {"median": statistics.median(times), "min": min(times), "n": len(times)}


def policies(mx):
    def none(self, out, state):
        return None

    def hidden_sync(self, out, state):
        t = time.perf_counter()
        mx.eval(out[0])
        state.setdefault("layer_s", {}).setdefault(self._idx, []).append(
            time.perf_counter() - t
        )

    def hidden_async(self, out, state):
        mx.async_eval(out[0])

    def window(self, out, state):
        mx.async_eval(out[0])
        prev = state.get("prev")
        if prev is not None:
            mx.eval(prev)
        state["prev"] = out[0]

    def window_all(self, out, state):
        from mlx.utils import tree_flatten

        cur = [a for _, a in tree_flatten(out) if isinstance(a, mx.array)]
        mx.async_eval(*cur)
        prev = state.get("prev")
        if prev:
            mx.eval(*prev)
        state["prev"] = cur

    def globals_only(self, out, state):
        if getattr(self, "layer_type", "") == "full_attention":
            hidden_sync(self, out, state)

    return {
        "stock": none,
        "hidden_sync": hidden_sync,
        "hidden_async_only": hidden_async,
        "window2": window,
        "window2_all_outputs": window_all,
        "global_layers_sync": globals_only,
    }


def main() -> int:
    import mlx.core as mx
    from mlx_vlm import load

    model, _ = load(sys.argv[1])
    lm = model.language_model
    layers = lm.model.layers
    pols = policies(mx)
    state: dict = {}
    current = {"fn": pols["stock"]}
    for i, layer in enumerate(layers):
        cls = type(layer)

        def make(cls):
            def call(self, *a, **k):
                out = cls.__call__(self, *a, **k)
                if a and a[0].shape[1] >= 256:
                    if self._idx == 0:
                        state["prev"] = None
                    current["fn"](self, out, state)
                return out

            return call

        layer.__class__ = type(cls.__name__, (cls,), {"__call__": make(cls)})
        layer._idx = i
    ids = (mx.arange(8192, dtype=mx.int32) % 5000 + 100)[None]
    result: dict = {
        "layers": len(layers),
        "types": [getattr(l, "layer_type", "?") for l in layers],
    }
    for name, fn in pols.items():
        runs = []
        for rep in range(3):
            current["fn"] = fn
            state.clear()
            cache = lm.make_cache()
            mx.eval([c.state for c in cache if c is not None and c.state])
            t0 = time.perf_counter()
            for s in range(0, 8192, 2048):
                out = lm(ids[:, s : s + 2048], cache=cache)
                mx.eval(out.logits if hasattr(out, "logits") else out)
            runs.append(time.perf_counter() - t0)
            if rep == 0 and name == "hidden_sync":
                result["layer_s_first"] = {
                    k: sum(v) for k, v in state.get("layer_s", {}).items()
                }
        result[name] = summarize(runs)
        print(name, result[name], flush=True)
    with open(sys.argv[2], "w") as f:
        json.dump(result, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
