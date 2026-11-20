"""Teacher-forced long-context proxy: a fixed document with a gold needle, scored by one prompt-logprobs forward.

``document`` builds the prompt (no nonce, no generation); ``gold_logprob`` sums the logprob the engine gave the gold
tokens, read from a ``prompt_logprobs`` response. The engine returns one entry per prompt token, first ``None``, each a
``{"token_id": int, "logprob": float, ...}`` dict (see ``yunshu_gateway/routers/completions.py``).
"""

from __future__ import annotations

import re

from .executors.identity import facts

GOLD = "7391"
_SENTENCE_END = re.compile(r"(?<=\.) ")
_QUESTION = "\nQuestion: what is the vault code?\nAnswer: "


def document(
    n_facts: int, depth: float, needle: str = "The vault code is 7391."
) -> tuple[str, str]:
    if not 0.0 <= depth <= 1.0:
        raise ValueError("depth must be in [0, 1]")
    sentences = _SENTENCE_END.split(facts(n_facts))
    k = round(depth * len(sentences))
    body = " ".join(sentences[:k] + [needle] + sentences[k:])
    return body + _QUESTION, GOLD


def gold_logprob(
    prompt_logprobs: list[dict | None], gold_token_ids: list[int]
) -> float:
    m = len(gold_token_ids)
    if m == 0:
        raise ValueError("gold_token_ids is empty")
    if len(prompt_logprobs) < m:
        raise ValueError("prompt_logprobs is shorter than the gold tokens")
    total = 0.0
    for entry, gid in zip(prompt_logprobs[-m:], gold_token_ids, strict=True):
        if not isinstance(entry, dict) or entry.get("token_id") != gid:
            raise ValueError(f"gold token {gid} missing from prompt_logprobs")
        lp = entry.get("logprob")
        if not isinstance(lp, (int, float)):
            raise ValueError(f"gold token {gid} has no logprob")
        total += float(lp)
    return total


def depths(k: int = 5) -> list[float]:
    if k < 1:
        raise ValueError("k must be >= 1")
    if k == 1:
        return [0.05]
    return [round(0.05 + i * (0.9 / (k - 1)), 4) for i in range(k)]
