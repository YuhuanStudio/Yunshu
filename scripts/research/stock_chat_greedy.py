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


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("request")
    ap.add_argument("--max-tokens", type=int, default=300)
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
        enable_thinking=False,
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
    for _ in range(a.max_tokens):
        t = int(mx.argmax(lg, axis=-1).item())
        if t in eos:
            break
        out.append(t)
        lg = lm(mx.array([[t]]), cache=cache).logits[:, -1]
        mx.eval(lg)
    text = tok.decode(out)
    print(
        json.dumps(
            {"prompt_tokens": len(ids), "calls": count_calls(text), "reply": text}
        ),
        flush=True,
    )
    return 0 if count_calls(text) >= 2 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
