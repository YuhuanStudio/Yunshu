"""Does the bound on blanks inside a forced tool call change what a real model writes?

Greedy-decodes a set of forced tool calls twice on the same weights, once under the grammar as served and once with
the bound removed, and compares the token ids. Exit 1 when any reply differs or has no call. Needs a GPU: run it
through gpuq or m3run.

    python scripts/research/forced_blank_bound_check.py MODEL_DIR
"""

from __future__ import annotations

import sys

ORDER = {
    "type": "function",
    "function": {
        "name": "create_order",
        "description": "Create an order",
        "parameters": {
            "type": "object",
            "properties": {
                "customer": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "city": {"type": "string"},
                    },
                    "required": ["name", "city"],
                },
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "sku": {"type": "string"},
                            "qty": {"type": "integer"},
                        },
                        "required": ["sku", "qty"],
                    },
                },
                "note": {"type": "string"},
            },
            "required": ["customer", "items"],
        },
    },
}
PROMPTS = (
    "Order 2 of SKU A1 and 5 of SKU B7 for Ada in Paris.",
    "Create an order for Bo, city Taipei: one X9. Add the note: leave at the door.",
    "Order for Chen in Tokyo: 3 of K2, 1 of K3, 4 of K4.",
    "幫 Dora（台北）下單：A1 兩個、B2 一個，備註請寄到公司。",
    "Order one of every SKU from Z1 to Z6 for Eve in Oslo, and format the call with indentation.",
)
MAX_TOKENS = 400


def differing(served: list[list[int]], unbounded: list[list[int]]) -> list[int]:
    """Indexes of the replies that differ between the two arms (a missing reply differs)."""
    n = max(len(served), len(unbounded))
    return [
        i
        for i in range(n)
        if served[i : i + 1] != unbounded[i : i + 1] or not served[i]
    ]


def replies(model, tok, grammar_module) -> list[list[int]]:
    import mlx.core as mx
    import numpy as np
    from mlx_lm.models.cache import make_prompt_cache

    out: list[list[int]] = []
    hf = getattr(tok, "_tokenizer", tok)
    for prompt in PROMPTS:
        grammar = grammar_module.compile_tool_grammar(
            [ORDER], hf, len(hf), tool_choice="required"
        )
        guide = grammar_module.ToolCallGuide(grammar, thinking_open=False)
        ids = hf.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tools=[ORDER],
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        cache = make_prompt_cache(model)
        x = mx.array([ids])
        reply: list[int] = []
        for _ in range(MAX_TOKENS):
            logits = model(x, cache=cache)[0, -1]
            row = guide.mask()
            if row is not None:
                bits = np.unpackbits(row.view(np.uint8), bitorder="little")
                keep = np.zeros(
                    logits.shape[0], dtype=bool
                )  # ids past the grammar: never
                width = min(len(bits), len(keep))
                keep[:width] = bits[:width].astype(bool)
                allowed = mx.array(keep)
                logits = mx.where(allowed, logits, -mx.inf)
            token = int(mx.argmax(logits).item())
            if token in grammar.eos_ids:
                break
            reply.append(token)
            guide.feed(token)
            x = mx.array([[token]])
        text = hf.decode(reply)
        print(repr(text), flush=True)
        out.append(reply if "</tool_call>" in text else [])  # a cut call counts as none
    return out


def main(path: str) -> int:
    from mlx_lm import load

    from yunshu_engine import tool_call_grammar

    model, tok = load(path)
    served = replies(model, tok, tool_call_grammar)
    tool_call_grammar._bounded = lambda schema: schema
    unbounded = replies(model, tok, tool_call_grammar)
    bad = differing(served, unbounded)
    print(f"RESULT {len(PROMPTS) - len(bad)}/{len(PROMPTS)} identical, differ: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
