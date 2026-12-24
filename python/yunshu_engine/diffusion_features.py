"""Model-agnostic diffusion feature middle-layer.

The reusable machinery behind SD-WebUI/ComfyUI-style features, extracted so it is NOT
re-implemented per model. A concrete model (Z-Image today, Flux/SD tomorrow) supplies
only a thin adapter: how to resolve a module path to (parent, attr, target), how to
remap checkpoint keys to its module names, and how to tokenize a prompt.

Generic here:
  - parse_prompt_attention   : A1111/ComfyUI (word:1.2)/[word] emphasis → segments.
  - build_token_weights      : align per-segment weights onto tokens via char offsets.
  - apply_prompt_weights     : DIRECTION-based weighting (survives RMSNorm'd captions).
  - parse_lora_tags          : inline <lora:NAME:WEIGHT>.
  (files and adapters: diffusion_adapters.py)

Per-model (NOT here): module naming, ControlNet architecture, tokenizer.
"""

from __future__ import annotations

import re

import mlx.core as mx

# ── Prompt emphasis (word:weight) — fully model-agnostic ──
_ATTN_RE = re.compile(
    r"""\\\(|\\\)|\\\[|\\]|\\\\|\\|\(|\[|:\s*([+-]?[.\d]+)\s*\)|\)|]|[^\\()\[\]:]+|:""",
    re.X,
)


def parse_prompt_attention(text: str):
    """A1111/ComfyUI emphasis → list of [segment_text, weight]. `(w)`=×1.1, `[w]`=÷1.1,
    nesting, explicit `(w:1.4)`, backslash escapes. No syntax → one weight-1.0 segment."""
    res: list[list] = []
    round_b: list[int] = []
    square_b: list[int] = []
    rb_mult, sb_mult = 1.1, 1.0 / 1.1

    def mul_from(start: int, m: float) -> None:
        for p in range(start, len(res)):
            res[p][1] *= m

    for mt in _ATTN_RE.finditer(text):
        tok, weight = mt.group(0), mt.group(1)
        if tok.startswith("\\"):
            res.append([tok[1:], 1.0])
        elif tok == "(":
            round_b.append(len(res))
        elif tok == "[":
            square_b.append(len(res))
        elif weight is not None and round_b:
            mul_from(round_b.pop(), float(weight))
        elif tok == ")" and round_b:
            mul_from(round_b.pop(), rb_mult)
        elif tok == "]" and square_b:
            mul_from(square_b.pop(), sb_mult)
        else:
            res.append([tok, 1.0])
    for pos in round_b:
        mul_from(pos, rb_mult)
    for pos in square_b:
        mul_from(pos, sb_mult)
    if not res:
        return [["", 1.0]]
    i = 0
    while i + 1 < len(res):
        if res[i][1] == res[i + 1][1]:
            res[i][0] += res[i + 1][0]
            res.pop(i + 1)
        else:
            i += 1
    return res


def build_token_weights(parsed, clean, formatted, offset_mapping, num_valid):
    """Map per-segment weights onto tokens by char offset (needs the tokenizer's
    offset_mapping). Tokens outside the clean-prompt span get weight 1.0. Returns a
    numpy float32 array of length num_valid."""
    import numpy as np

    cw: list[float] = []
    for seg, w in parsed:
        cw.extend([w] * len(seg))
    weights = np.ones((num_valid,), dtype=np.float32)
    cidx = formatted.find(clean)
    if cidx < 0 or offset_mapping is None:
        return weights
    for ti in range(num_valid):
        s, e = int(offset_mapping[ti][0]), int(offset_mapping[ti][1])
        if e <= s:
            continue
        rel = (s + e) // 2 - cidx
        if 0 <= rel < len(cw):
            weights[ti] = cw[rel]
    return weights


def apply_prompt_weights(cap_feats, token_weights):
    """DIRECTION-based emphasis: scale each token's deviation from the baseline (mean
    token). Magnitude-scaling (A1111/CLIP) is a no-op when the model RMSNorms the
    caption; scaling the deviation changes post-norm direction → real effect.
    cap_feats [seq, dim], token_weights [seq]."""
    wv = mx.array(token_weights)[:, None]
    baseline = mx.mean(cap_feats, axis=0, keepdims=True)
    return baseline + wv * (cap_feats - baseline)


# ── Inline LoRA <lora:NAME:WEIGHT> — model-agnostic ──
_LORA_TAG_RE = re.compile(r"<lora:\s*([^:>]+?)\s*(?::\s*([+-]?[\d.]+)\s*)?>", re.I)


def parse_lora_tags(prompt: str):
    """Extract <lora:NAME:WEIGHT> tags → (clean_prompt, [(name, weight), ...])."""
    tags = [
        (m.group(1).strip(), float(m.group(2)) if m.group(2) else 1.0)
        for m in _LORA_TAG_RE.finditer(prompt)
    ]
    clean = re.sub(r"\s{2,}", " ", _LORA_TAG_RE.sub("", prompt)).strip()
    return clean, tags
