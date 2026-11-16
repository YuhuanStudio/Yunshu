"""Record decode-step expert routing of a MoE checkpoint (resident weights, no streaming).

  estream_trace_decode.py MODEL OUT.npz [--tokens 400] [--prompts code prose zh agentic]

Every layer's ``switch_mlp`` gets its class swapped for a subclass whose ``__call__`` records the routed expert ids
and then runs the original call (parameters and outputs unchanged). Only single-row calls are kept, i.e. decode
steps; calls with more rows (prefill, speculative verify) are ignored. Greedy decode, one prompt at a time.

Output npz: ``d/<prompt>/<layer>`` int32 [steps, top_k] (one row per decode step, the step's routed experts), and
``meta`` (JSON string): model, prompts, layers, num_experts (per layer), top_k (per layer), steps (per prompt),
tokens (requested budget). EOS can end a prompt early; its real step count is in ``steps``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys

import numpy as np

PROMPTS = {
    "code": "Write a complete Python module implementing an LRU cache with TTL expiry, thread safety and pytest tests.",
    "prose": "Write a long, detailed essay about the history of the printing press and how it changed European society.",
    "zh": "請用繁體中文寫一篇長文，說明台灣夜市的歷史、飲食文化與它對城市生活的影響，並分段列出重點。",
    "agentic": (
        "You are an agent with the tools search(query), read_file(path) and run_shell(cmd). The user asks: find every "
        "TODO comment in the repository, read the files that contain them, and report a summary. Reply with a JSON "
        'list of tool calls only, each like {"tool": "...", "arguments": {...}}.'
    ),
}
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")
REC: dict[str, dict[int, list[np.ndarray]]] = {}
CUR: list[str | None] = [None]


def find_switch(mod, path: str = "", out: list | None = None) -> list:
    """(layer, path, module) for every ``switch_mlp`` under ``mod`` (mlx Module trees are dict-like)."""
    out = [] if out is None else out
    for k, v in mod.items():
        p = f"{path}.{k}" if path else k
        if k == "switch_mlp" and hasattr(v, "gate_proj"):
            m = _LAYER.search(p + ".")
            if m is None:
                raise SystemExit(f"switch_mlp without a layer index: {p}")
            out.append((int(m.group(1)), p, v))
        elif hasattr(v, "items") and not isinstance(v, (str, bytes)):
            find_switch(v, p, out)
        elif isinstance(v, (list, tuple)):
            for i, c in enumerate(v):
                if hasattr(c, "items"):
                    find_switch(c, f"{p}.{i}", out)
    return out


def hook(mod, layer: int) -> None:
    import mlx.core as mx

    cls = type(mod)

    def __call__(self, x, indices):  # noqa: N807 - replaces the instance's class __call__
        shape = indices.shape
        rows = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
        if CUR[0] is not None and rows == 1:
            mx.eval(indices)
            ids = np.asarray(indices).reshape(-1).astype(np.int32)
            REC.setdefault(CUR[0], {}).setdefault(layer, []).append(ids)
        return cls.__call__(self, x, indices)

    mod.__class__ = type(cls.__name__ + "Traced", (cls,), {"__call__": __call__})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument("--prompts", nargs="+", default=list(PROMPTS), choices=list(PROMPTS))
    a = ap.parse_args()
    out = a.out if a.out.endswith(".npz") else a.out + ".npz"

    from mlx_vlm import load
    from mlx_vlm.generate import stream_generate

    model, processor = load(a.model, lazy=False)
    switches = sorted(find_switch(model), key=lambda t: t[0])
    if not switches:
        raise SystemExit("no switch_mlp modules found (not a MoE checkpoint?)")
    layers = [layer for layer, _, _ in switches]
    if len(set(layers)) != len(layers):
        raise SystemExit("duplicate layer index among switch_mlp modules")
    num_experts = {}
    for layer, path, mod in switches:
        hook(mod, layer)
        num_experts[layer] = int(mod.gate_proj.weight.shape[0])
    tok = getattr(processor, "tokenizer", processor)
    steps = {}
    for name in a.prompts:
        text = PROMPTS[name]
        if getattr(tok, "chat_template", None):
            text = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        CUR[0] = name
        n = 0
        for _ in stream_generate(model, processor, text, max_tokens=a.tokens, temperature=0.0):
            n += 1
        CUR[0] = None
        steps[name] = n
        print(f"{name}: {n} tokens, decode rows recorded per layer {len(REC.get(name, {}).get(layers[0], []))}", flush=True)

    arrays, top_k = {}, {}
    for name in a.prompts:
        for layer in layers:
            rows = REC.get(name, {}).get(layer, [])
            if not rows:
                continue
            arr = np.stack(rows).astype(np.int32)
            top_k[layer] = int(arr.shape[1])
            arrays[f"d/{name}/{layer}"] = arr
    meta = dict(
        model=a.model,
        prompts=list(a.prompts),
        layers=layers,
        num_experts={str(k): v for k, v in num_experts.items()},
        top_k={str(k): v for k, v in top_k.items()},
        steps=steps,
        tokens=a.tokens,
    )
    np.savez(out, meta=np.array(json.dumps(meta)), **arrays)
    print(f"wrote {out}: {len(arrays)} traces", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
