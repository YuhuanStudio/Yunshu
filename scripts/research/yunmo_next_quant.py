"""Yunmo-Next quantization probe: bf16 vs affine 8/4-bit Linear layers (KL of logits, greedy text, size).

    python yunmo_next_quant.py --model DIR [--group 32]

Quantized: every nn.Linear whose input width the group divides (q/k/v/o, MLP, KDA f/g/b projections where they
fit). Never quantized: embedding / tied head, depth routers, norms, conv taps, A_log / dt_bias.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "python")

PROMPTS = [
    "<|start|>system<|channel|>analysis<|message|>推理強度：無<|end|><|start|>user<|channel|>analysis<|message|>台灣最高的山是什麼？<|end|><|start|>assistant<|channel|>final<|message|>",
    "<|start|>system<|channel|>analysis<|message|>推理強度：無<|end|><|start|>user<|channel|>analysis<|message|>37 加 58 等於多少？請只回答數字。<|end|><|start|>assistant<|channel|>final<|message|>",
    "<|start|>system<|channel|>analysis<|message|>推理強度：無<|end|><|start|>user<|channel|>analysis<|message|>請寫一個三句話的短故事，主角是一隻想學游泳的貓。<|end|><|start|>assistant<|channel|>final<|message|>",
]
STOPS = {65281, 65287, 65288}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--group", type=int, default=32)
    ap.add_argument("--gen", type=int, default=60)
    a = ap.parse_args()
    import mlx.core as mx
    import mlx.nn as nn
    from tokenizers import Tokenizer

    from yunshu_engine.arch.yunmo_next.model import Model, ModelArgs

    root = Path(a.model)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    cfg = json.loads((root / "config.json").read_text())

    def build() -> Model:
        m = Model(ModelArgs.from_dict(cfg))
        w = m.sanitize(mx.load(str(root / "model.safetensors")))
        m.load_weights(list(w.items()), strict=True)
        mx.eval(m.parameters())
        return m

    def nbytes(m) -> float:
        from mlx.utils import tree_flatten

        return sum(v.nbytes for _, v in tree_flatten(m.parameters())) / 2**20

    def greedy(m, ids, n):
        cache = m.make_cache()
        x = mx.array(ids)[None]
        out = []
        for _ in range(n):
            t = int(mx.argmax(m(x, cache=cache)[0, -1]))
            if t in STOPS:
                break
            out.append(t)
            x = mx.array([[t]])
        return tok.decode(out)

    ids = [tok.encode(p, add_special_tokens=False).ids for p in PROMPTS]
    ids = [[65280] + i for i in ids]
    base = build()
    ref_logits = [np.array(base(mx.array(i)[None])[0].astype(mx.float32)) for i in ids]
    ref_text = [greedy(base, i, a.gen) for i in ids]
    print(f"bf16 {nbytes(base):.0f} MiB")
    for t in ref_text:
        print("  bf16:", repr(t))
    del base
    for bits in (8, 4):
        m = build()
        n_q = [0]

        def pred(path, mod):
            ok = (
                isinstance(mod, nn.Linear)
                and mod.weight.shape[-1] % a.group == 0
                and mod.weight.shape[0] % 8 == 0
            )
            n_q[0] += ok
            return ok

        nn.quantize(m, a.group, bits, class_predicate=pred)
        mx.eval(m.parameters())
        print(
            f"{bits}-bit g{a.group}: {n_q[0]} Linear layers quantized, {nbytes(m):.0f} MiB"
        )
        kls, top1 = [], []
        for i, ref in zip(ids, ref_logits, strict=True):
            got = np.array(m(mx.array(i)[None])[0].astype(mx.float32))
            lr = ref - ref.max(-1, keepdims=True)
            lr = lr - np.log(np.exp(lr).sum(-1, keepdims=True))
            lg = got - got.max(-1, keepdims=True)
            lg = lg - np.log(np.exp(lg).sum(-1, keepdims=True))
            kls.append((np.exp(lr) * (lr - lg)).sum(-1).mean())
            top1.append((got.argmax(-1) == ref.argmax(-1)).mean())
        print(
            f"  KL(bf16||q) mean per prompt {np.round(kls, 5).tolist()}  top1 {np.round(top1, 3).tolist()}"
        )
        for i, r in zip(ids, ref_text, strict=True):
            t = greedy(m, i, a.gen)
            print(f"  {bits}b same_as_bf16={t == r}:", repr(t))
        del m


if __name__ == "__main__":
    main()
