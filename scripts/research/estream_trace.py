"""Record routed-expert choices of a MoE checkpoint (decode per token, prefill per chunk) for offline hit-rate replay.

  estream_trace.py MODEL_DIR --out OUT.npz [--tokens 300]

Wraps every layer's ``switch_mlp`` with a recorder (one host sync per call: a measurement, not a serving path).
Prompts: prose, code, agentic JSON. Output keys: ``d/<prompt>/<layer>`` int16 [steps, K] (decode),
``p/<prompt>/<layer>`` int32 [E] (prefill choice counts), ``meta`` json.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_vlm import load
from mlx_vlm.generate import stream_generate

PROMPTS = {
    "prose": "Write a long, detailed essay about the history of the printing press and how it changed European society, "
    "covering Gutenberg, the spread of literacy, the Reformation, and the rise of newspapers.",
    "code": "Write a complete Python module implementing an LRU cache with TTL expiry, thread safety, a decorator interface, "
    "and thorough unit tests using pytest. Explain each design decision in comments.",
    "agent": "You are a coding agent. A user reports that their web server leaks file descriptors after many requests. "
    "Think step by step, list the shell commands you would run to diagnose it, then output a JSON object with fields "
    "'hypotheses' (array of strings) and 'next_actions' (array of objects with 'tool' and 'args').",
}


class Rec:
    def __init__(self, inner, layer, store):
        self.inner, self.layer, self.store = inner, layer, store

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __call__(self, x, indices):
        mx.eval(indices)
        a = np.array(indices)
        self.store.append((self.layer, a.reshape(-1, a.shape[-1]).astype(np.int16)))
        return self.inner(x, indices)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=300)
    a = ap.parse_args()
    t0 = time.time()
    model, processor = load(a.model)
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)
    store: list = []
    layers = {}
    for name, mod in model.named_modules():
        if hasattr(mod, "switch_mlp") and not isinstance(mod.switch_mlp, Rec):
            m = re.search(r"layers\.(\d+)", name)
            if m is None:
                continue  # MTP head etc. are not on the decode path
            lid = int(m.group(1))
            layers[lid] = mod
            mod.switch_mlp = Rec(mod.switch_mlp, lid, store)
    n_exp = None
    print(f"wrapped {len(layers)} layers", flush=True)
    out: dict = {}
    for pname, prompt in PROMPTS.items():
        store.clear()
        text = prompt
        tok = getattr(processor, "tokenizer", processor)
        if getattr(tok, "chat_template", None):
            text = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        n = 0
        for _ in stream_generate(
            model, processor, text, max_tokens=a.tokens, temperature=0.0
        ):
            n += 1
        # calls: first call per layer is the prefill chunk (T>1), later calls are decode (T=1)
        per: dict = {}
        for lid, arr in store:
            per.setdefault(lid, []).append(arr)
        for lid, chunks in per.items():
            pre = [c for c in chunks if c.shape[0] > 1]
            dec = [c for c in chunks if c.shape[0] == 1]
            if dec:
                out[f"d/{pname}/{lid}"] = np.concatenate(dec)
            if pre:
                allp = np.concatenate(pre)
                e = int(allp.max()) + 1
                out[f"p/{pname}/{lid}"] = np.bincount(
                    allp.reshape(-1), minlength=e
                ).astype(np.int32)
        print(f"{pname}: {n} generated, {len(per)} layers traced", flush=True)
    meta = dict(
        model=a.model, tokens=a.tokens, layers=sorted(layers), prompts=list(PROMPTS)
    )
    np.savez_compressed(a.out, meta=np.array(json.dumps(meta)), **out)
    print("complete", a.out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
