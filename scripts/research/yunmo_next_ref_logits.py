"""Reference logits of Yunmo-Next from the checkpoint's own PyTorch code (CPU, fp32 checkpoint).

    python yunmo_next_ref_logits.py --model DIR --out ref.npz [--window 8]

DIR holds config.json, model.fp32.safetensors, tokenizer.json and code/yunmo_next (the release layout). The
recurrent layers run the package's token-loop ``ReferenceKimiDeltaAttention`` (no FLA on CPU).
"""

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np

PROMPTS = [
    "臺灣最高的山是玉山，海拔三千九百五十二公尺。",
    "The quick brown fox jumps over the lazy dog. 人工智慧正在改變世界，從語言模型到自動駕駛，各行各業都受到影響。"
    " def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n" * 2,
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=None)
    a = ap.parse_args()
    root = Path(a.model)
    sys.path.insert(0, str(root / "code"))
    import torch
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    from yunmo_next.config import YunmoNextConfig
    from yunmo_next.model import YunmoNextForCausalLM

    raw = json.loads((root / "config.json").read_text())
    names = {f.name for f in fields(YunmoNextConfig)}
    kw = {k: v for k, v in raw.items() if k in names}
    if a.window:
        kw["attention_window"] = a.window
    cfg = YunmoNextConfig(**kw)
    model = YunmoNextForCausalLM(cfg).eval()
    sd = {
        k.removeprefix("model."): v
        for k, v in load_file(str(root / "model.fp32.safetensors")).items()
    }
    missing = model.load_state_dict(sd, strict=False)
    assert not missing.missing_keys, missing.missing_keys[:5]
    assert not missing.unexpected_keys, missing.unexpected_keys[:5]
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    out = {}
    for i, p in enumerate(PROMPTS):
        ids = [65280] + tok.encode(p, add_special_tokens=False).ids
        with torch.inference_mode():
            logits = model(torch.tensor([ids]), materialize_logits=True).logits
        out[f"ids{i}"] = np.array(ids)
        out[f"logits{i}"] = logits[0].float().numpy()
        print(i, len(ids), int(logits[0, -1].argmax()), flush=True)
    np.savez(a.out, **out)


if __name__ == "__main__":
    main()
