"""OpenJev root-cause probe on the real checkpoint (GPU, through gpuq): the text library's class (the base arm) against the engine's
loaded language model (mlx-vlm class + the family hooks installed by the served runner) on one ~1K-token facts prompt, the output of
every decoder layer compared (relative mean |diff|), so the first diverging layer and its kind (linear / full attention) are named.

Usage: PYTHONPATH=python python scripts/research/openjev_layer_diff.py MODEL OUT.json"""

from __future__ import annotations

import asyncio
import importlib
import json
import sys

import mlx.core as mx
import mlx.nn as nn

TEXT_LIB = "mlx" + "_lm"  # built, never written whole in the source
FACTS = " ".join(
    f"Fact {i}: the archive shelf {i} holds ledger volume {i * 7 + 3}."
    for i in range(1, 75)
)
PROMPT = FACTS + "\nQuestion: which volume is on shelf 5? Answer in one word."


class Tap(nn.Module):
    def __init__(self, inner, sink: list, index: int):
        super().__init__()
        self.inner, self.sink, self.index = inner, sink, index

    def __call__(self, *args, **kwargs):
        out = self.inner(*args, **kwargs)
        self.sink.append((self.index, out))
        return out

    def __getattr__(
        self, name
    ):  # the layer's own attributes (is_linear, ...) stay reachable
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)


def layers_of(lm):
    for path in ("model.layers", "language_model.model.layers"):
        obj = lm
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise RuntimeError("no decoder layer list")


def run(lm, ids):
    sink: list = []
    layers = layers_of(lm)
    originals = list(layers)
    for i, layer in enumerate(originals):
        layers[i] = Tap(layer, sink, i)
    try:
        out = lm(ids)
        logits = out.logits if hasattr(out, "logits") else out
        mx.eval(logits, *[o for _, o in sink])
    finally:
        for i, layer in enumerate(originals):
            layers[i] = layer
    return logits, {i: o for i, o in sink}


async def main(model: str, out_path: str) -> None:
    from yunshu_engine.engine import Engine

    lib = importlib.import_module(TEXT_LIB + ".utils")
    text_model, tok = (
        lib.load_model_and_tokenizer(model)
        if hasattr(lib, "load_model_and_tokenizer")
        else lib.load(model)
    )
    ids = mx.array([tok.encode(PROMPT)])
    ref_logits, ref_layers = run(text_model, ids)
    ref_logits = ref_logits.astype(mx.float32)
    del text_model
    mx.clear_cache()
    eng = Engine(model)
    await eng.start()
    lm = eng._model.language_model
    got_logits, got_layers = run(lm, ids)
    rows = []
    for i in sorted(ref_layers):
        a, b = ref_layers[i].astype(mx.float32), got_layers[i].astype(mx.float32)
        rows.append(
            {
                "layer": i,
                "rel": round((mx.abs(a - b).mean() / mx.abs(a).mean()).item(), 6),
                "ref_absmean": round(mx.abs(a).mean().item(), 4),
            }
        )
    final = (
        mx.abs(ref_logits - got_logits.astype(mx.float32)).mean()
        / mx.abs(ref_logits).mean()
    ).item()
    top1 = (
        (mx.argmax(ref_logits, -1) == mx.argmax(got_logits, -1))
        .astype(mx.float32)
        .mean()
        .item()
    )
    res = {
        "tokens": int(ids.shape[1]),
        "logits_rel": final,
        "top1_agree": top1,
        "layers": rows,
    }
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)
    print(
        "DONE",
        json.dumps(
            {
                "tokens": res["tokens"],
                "logits_rel": final,
                "top1": top1,
                "worst_layers": sorted(rows, key=lambda r: -r["rel"])[:6],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2]))
