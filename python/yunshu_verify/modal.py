"""Modal proxies (M13): pure helpers for comparing the embedding vectors of two arms, no server.

An embedding model has no logprob to teacher-force, so the A/B proxy is the vector itself: the cosine of the base and candidate vector of the
same text. ``COS_TOL`` comes from the dtype: per-element relative noise ``e = 2**-8`` (bf16) leaves a cosine deficit of about ``e**2 / 2`` = 8e-6;
the tolerance is ten times that. A lossless change moves the cosine by 0.0 (the A/A of the same tree is bit-identical).
ASR / TTS / image proxies (gold-transcript logprob, codec-token KLD, latent MSE) need a scoring endpoint the server does not expose; they stay
out until it does.
"""

from __future__ import annotations

import math

COS_TOL = 1e-4  # 1 - cosine of one text's vector between the arms (see the module doc)

CORPUS = [
    "A cat sat on the warm windowsill.",
    "Quarterly earnings beat expectations as the stock market rallied.",
    "def add(a, b):\n    return a + b",
    "How do I reset my password if I no longer have access to my email?",
    "東京は日本の首都であり、世界最大の都市圏の一つです。",
    "The mitochondria is the powerhouse of the cell, converting nutrients into ATP through oxidative phosphorylation.",
    "ok",
    " ".join(["The quick brown fox jumps over the lazy dog."] * 40),
]


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"vectors of length {len(a)} and {len(b)}")
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if not na or not nb:
        raise ValueError("a zero vector has no direction")
    return sum(x * y for x, y in zip(a, b, strict=True)) / (na * nb)


def compare(base: dict, cand: dict, cos_tol: float = COS_TOL) -> dict:
    """Per-text ``1 - cosine`` base -> cand. ``moved`` names every text over the tolerance; a text or dimension that differs is ``missing``
    (fail closed)."""
    moved, missing = [], []
    bv, cv = base.get("vectors") or [], cand.get("vectors") or []
    if not bv or not cv:
        return {
            "ok": False,
            "moved": [],
            "missing": ["vectors"],
            "numbers": {"cos_gap": []},
        }
    if len(bv) != len(cv):
        missing.append(f"{len(bv)} vs {len(cv)} vectors")
        return {
            "ok": False,
            "moved": [],
            "missing": missing,
            "numbers": {"cos_gap": []},
        }
    gaps = []
    for i, (b, c) in enumerate(zip(bv, cv, strict=True)):
        try:
            gap = 1.0 - cosine(b, c)
        except ValueError as exc:
            missing.append(f"text {i}: {exc}")
            continue
        gaps.append(round(gap, 9))
        if gap > cos_tol:
            moved.append(f"text {i}: 1 - cosine {gap:.2e} (> {cos_tol:.0e})")
    return {
        "ok": not moved and not missing,
        "moved": moved,
        "missing": missing,
        "numbers": {"cos_gap": gaps, "max_cos_gap": max(gaps, default=None)},
    }
