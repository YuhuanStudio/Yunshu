"""Record decode-step expert routing of a MoE checkpoint through the streaming arenas.

  estream_trace_decode.py MODEL OUT.npz [--tokens 400] [--prompts code prose zh agentic] [--fraction 0.5]

The model is loaded with expert streaming attached (``expert_stream.attach``; the output equals the resident run bit
for bit, and the routing is the router's, not the policy's), and every arena's ``recorder`` hook receives the host-side
expert ids of each layer call. Only single-row calls are kept, i.e. decode steps; prefill and multi-row calls are
ignored. Greedy decode, one prompt at a time. No trace at all is an error.

Output npz: ``d/<prompt>/<layer>`` int32 [steps, top_k] (one row per decode step), and ``meta`` (JSON string): model,
prompts, layers, num_experts (per layer), top_k (per layer), steps (per prompt), tokens.
"""

from __future__ import annotations

import argparse
import json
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
REC: dict[str, dict[int, list[np.ndarray]]] = {}
CUR: list[str | None] = [None]


def record(layer: int, host: np.ndarray) -> None:
    if CUR[0] is not None and host.shape[0] == 1:
        REC.setdefault(CUR[0], {}).setdefault(layer, []).append(
            host[0].astype(np.int32)
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument(
        "--prompts", nargs="+", default=list(PROMPTS), choices=list(PROMPTS)
    )
    ap.add_argument("--fraction", type=float, default=0.5)
    a = ap.parse_args()
    out = a.out if a.out.endswith(".npz") else a.out + ".npz"

    from mlx_vlm import load
    from mlx_vlm.generate import stream_generate

    from yunshu_engine import expert_stream as es

    model, processor = load(a.model, lazy=True)
    arenas = es.attach(model, a.model, a.fraction)
    for arena in arenas:
        arena.recorder = record
    import mlx.core as mx

    mx.eval(model.parameters())
    layers = [arena.layer for arena in arenas]
    num_experts = {arena.layer: arena.num_experts for arena in arenas}
    tok = getattr(processor, "tokenizer", processor)
    steps = {}
    for name in a.prompts:
        text = PROMPTS[name]
        if getattr(tok, "chat_template", None):
            text = tok.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
            )
        CUR[0] = name
        n = 0
        for _ in stream_generate(
            model, processor, text, max_tokens=a.tokens, temperature=0.0
        ):
            n += 1
        CUR[0] = None
        steps[name] = n
        print(
            f"{name}: {n} tokens, decode rows recorded per layer {len(REC.get(name, {}).get(layers[0], []))}",
            flush=True,
        )

    arrays, top_k = {}, {}
    for name in a.prompts:
        for layer in layers:
            rows = REC.get(name, {}).get(layer, [])
            if rows:
                arr = np.stack(rows).astype(np.int32)
                top_k[layer] = int(arr.shape[1])
                arrays[f"d/{name}/{layer}"] = arr
    if not arrays:
        print(
            "no decode routing was recorded: the recorder never saw a single-row call",
            file=sys.stderr,
        )
        return 1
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
