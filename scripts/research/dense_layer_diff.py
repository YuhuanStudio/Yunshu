"""Where does ``DenseBatch`` first differ from the model's own forward? Per layer, at decode positions.

One real prompt is prefilled twice (the model's own cache and the dense batch's slots). Each decode step runs the stock
layers by hand (``input_layernorm`` -> attention -> residual -> ``post_attention_layernorm`` -> MLP -> residual) and the
dense batch's forward with its stage trace on; the maximum absolute difference of the attention output, the MLP output
and the residual stream is reported per layer, then the logits.

  dense_layer_diff.py --model DIR --n 1024 --steps 3 --out F.jsonl
"""

from __future__ import annotations

import argparse
import json


def stock_stages(lm, cache, token):
    """Per layer (attn out, mlp out, residual) of the model's own decoder for one decode token, then logits."""
    import mlx.core as mx

    from yunshu_engine.round_driver import dense

    body, top = dense._parts(lm)
    x = body.embed_tokens(mx.array([[token]], dtype=mx.int32))
    stages = []
    for layer, c in zip(body.layers, cache, strict=True):
        a = layer.self_attn(layer.input_layernorm(x), None, c)
        x = x + a
        m = layer.mlp(layer.post_attention_layernorm(x))
        x = x + m
        stages.append((a[0, 0], m[0, 0], x[0, 0]))
    h = body.norm(x)
    head = getattr(top, "lm_head", None)
    logits = head(h) if head is not None else body.embed_tokens.as_linear(h)
    return stages, logits[0, 0]


def dense_stages(batch, token):
    """The same stages from the dense batch's trace (one row)."""
    import mlx.core as mx

    batch.trace = []
    logits = batch.forward([1], mx.array([token], dtype=mx.int32))
    mx.eval(logits, [a for _, a in batch.trace])
    by = {name: a[0] for name, a in batch.trace}
    n = len(batch.layers)
    stages = [(by[f"{i}.attn"], by[f"{i}.mlp"], by[f"{i}.out"]) for i in range(n)]
    batch.commit([1])
    return stages, logits[0]


def diff(a, b):
    import mlx.core as mx

    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())


def compare(model, ids, feeds):
    """Rows of per-layer max-abs differences for each feed token."""
    from types import SimpleNamespace

    import mlx.core as mx

    from yunshu_engine.round_driver import dense

    lm = model.language_model
    stock_cache = lm.make_cache()
    lm(mx.array(ids, dtype=mx.int32)[None], cache=stock_cache)
    row_cache = lm.make_cache()
    lm(mx.array(ids, dtype=mx.int32)[None], cache=row_cache)
    mx.eval([c.keys for c in stock_cache], [c.keys for c in row_cache])
    batch = dense.DenseBatch(lm)
    row = SimpleNamespace(cache=row_cache, n=len(ids), slot=None, generated=0)
    batch.join([row])
    out = []
    for step, tok in enumerate(feeds):
        s_stages, s_logits = stock_stages(lm, stock_cache, tok)
        d_stages, d_logits = dense_stages(batch, tok)
        mx.eval(s_logits, d_logits, [a for st in s_stages for a in st])
        layers = [
            dict(
                layer=i,
                attn=diff(s[0], d[0]),
                mlp=diff(s[1], d[1]),
                resid=diff(s[2], d[2]),
            )
            for i, (s, d) in enumerate(zip(s_stages, d_stages, strict=True))
        ]
        out.append(dict(step=step, layers=layers, logits=diff(s_logits, d_logits)))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    from pathlib import Path

    from mlx_vlm.utils import load_model

    model = load_model(Path(a.model), lazy=False)
    config = json.loads((Path(a.model) / "config.json").read_text())
    vocab = int(config.get("vocab_size", 32000))
    ids = [4 + (7 * i + 13 * (i // 5)) % (vocab - 4) for i in range(a.n)]
    feeds = [ids[(31 * k + 7) % a.n] for k in range(a.steps)]
    with open(a.out, "x") as fh:
        for row in compare(model, ids, feeds):
            fh.write(json.dumps(row) + "\n")
            worst = max(row["layers"], key=lambda r: max(r["attn"], r["mlp"]))
            print(
                json.dumps(dict(step=row["step"], logits=row["logits"], worst=worst)),
                flush=True,
            )
        fh.write(json.dumps(dict(complete=True)) + "\n")


if __name__ == "__main__":
    main()
