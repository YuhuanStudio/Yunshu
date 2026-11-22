"""Stock mlx-vlm greedy reply to a chat request (messages + tools in a JSON file), thinking off, no Yunshu kernel imported.

    stock_chat_greedy.py MODEL REQUEST.json [--max-tokens 300]
Prints one JSON line: the reply text and how many tool calls it holds (the Qwen `<tool_call>` marker count).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys


def count_calls(text: str) -> int:
    return text.count("<tool_call>")


def top2_margin(logprobs: list[float]) -> tuple[int, float]:
    """The argmax index and its log-probability lead over the runner-up (0.0 = a tie)."""
    order = sorted(range(len(logprobs)), key=lambda i: -logprobs[i])
    return order[0], logprobs[order[0]] - logprobs[order[1]]


def thinking_closed(text: str) -> bool:
    """The reply left its thinking block (a `</think>` follows): the answer exists."""
    return "</think>" in text


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("request")
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument(
        "--margins", action="store_true", help="print the top-1 lead of every step"
    )
    ap.add_argument("--thinking", action="store_true", help="chat template thinking on")
    a = ap.parse_args(argv)
    import mlx.core as mx
    import numpy as np
    from mlx_vlm import load
    from mlx_vlm.models import cache as vcache

    req = json.loads(pathlib.Path(a.request).read_text())
    model, proc = load(a.model)
    tok = getattr(proc, "tokenizer", proc)
    ids = tok.apply_chat_template(
        req["messages"],
        tools=req.get("tools"),
        add_generation_prompt=True,
        tokenize=True,
        enable_thinking=a.thinking,
    )
    ids = [int(i) for i in (ids["input_ids"] if hasattr(ids, "keys") else ids)]
    lm = model.language_model
    eos = {
        i
        for i in (tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>"))
        if isinstance(i, int)
    }
    cache = vcache.make_prompt_cache(lm)
    x = np.asarray(ids)[None]
    lg = None
    for c in range(0, x.shape[1], 2048):
        lg = lm(mx.array(x[:, c : c + 2048]), cache=cache).logits[:, -1]
        mx.eval(lg)
    out: list[int] = []
    margins: list[dict] = []
    for _ in range(a.max_tokens):
        t = int(mx.argmax(lg, axis=-1).item())
        if a.margins:
            top = mx.argsort(lg[0])[-2:]
            lp = lg[0] - mx.logsumexp(lg[0])
            second = int(top[0].item())
            margins.append(
                {
                    "tok": tok.decode([t]),
                    "margin": round(float(lp[t].item() - lp[second].item()), 4),
                    "runner_up": tok.decode([second]),
                }
            )
        if t in eos:
            break
        out.append(t)
        lg = lm(mx.array([[t]]), cache=cache).logits[:, -1]
        mx.eval(lg)
    text = tok.decode(out)
    print(
        json.dumps(
            {
                "prompt_tokens": len(ids),
                "calls": count_calls(text),
                "tokens": len(out),
                "think_closed": thinking_closed(text),
                "margins": margins,
                "reply": text,
            }
        ),
        flush=True,
    )
    if a.thinking:
        return 0 if thinking_closed(text) else 1
    return 0 if count_calls(text) >= 2 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
