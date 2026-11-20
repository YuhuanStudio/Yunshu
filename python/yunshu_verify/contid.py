"""Continuous identity: max |dlogprob|, KLD per token and the first divergence between two teacher-forced captures.

A capture is ``{window: [{"token_id", "logprob", "top_logprobs": [{"token_id", "logprob"}, ...]}, ...]}``, the format of
``ab.compare_logprobs``. Pure functions (stdlib only, no MLX, no I/O).
"""

from __future__ import annotations

import math
from typing import Any

EPS = 1e-12


def _kl_position(ref_top: list[dict], cand_top: list[dict]) -> float:
    """KL(ref || cand) at one position over the union of both top-k ids, plus an ``other`` bucket for each side's missing mass."""
    p = {e["token_id"]: math.exp(e["logprob"]) for e in ref_top}
    q = {e["token_id"]: math.exp(e["logprob"]) for e in cand_top}
    p_other = max(0.0, 1.0 - sum(p.values()))
    q_other = max(0.0, 1.0 - sum(q.values()))
    kl = 0.0
    for tok in set(p) | set(q):
        pi = p.get(tok, 0.0)
        if pi > 0.0:
            kl += pi * math.log((pi + EPS) / (q.get(tok, 0.0) + EPS))
    if p_other > 0.0:
        kl += p_other * math.log((p_other + EPS) / (q_other + EPS))
    return kl


def compare(ref: list[dict], cand: list[dict]) -> dict:
    """Compare one window's positions: first divergence, max |dlogprob| on equal tokens, KLD per token, top-1 agreement."""
    if len(ref) != len(cand):
        raise ValueError(
            f"capture lengths differ: ref has {len(ref)} positions, cand has {len(cand)}"
        )
    n = len(ref)
    first_divergence = None
    max_abs_dlp = 0.0
    same = 0
    klds = []
    for i, (a, b) in enumerate(zip(ref, cand, strict=True)):
        klds.append(_kl_position(a["top_logprobs"], b["top_logprobs"]))
        if a["token_id"] == b["token_id"]:
            same += 1
            max_abs_dlp = max(max_abs_dlp, abs(a["logprob"] - b["logprob"]))
        elif first_divergence is None:
            first_divergence = i
    return {
        "n": n,
        "first_divergence": first_divergence,
        "max_abs_dlogprob": max_abs_dlp,
        "kld_mean": sum(klds) / n if n else 0.0,
        "kld_max": max(klds) if n else 0.0,
        "top1_agree": same / n if n else 1.0,
    }


def compare_windows(ref: dict, cand: dict) -> dict:
    """Per-window ``compare`` plus ``worst``: the window with the largest mean KLD (None when there are no windows)."""
    if set(ref) != set(cand):
        raise ValueError(
            f"window sets differ: only in ref {sorted(set(ref) - set(cand))}, only in cand {sorted(set(cand) - set(ref))}"
        )
    out: dict[str, Any] = {name: compare(ref[name], cand[name]) for name in ref}
    out["worst"] = max(out, key=lambda k: out[k]["kld_mean"]) if out else None
    return out


def judge(result: dict, *, max_dlogprob: float, max_kld: float) -> list[str]:
    """Reasons the comparison fails (empty = pass): a divergence, a window with max |dlogprob| or mean KLD over its bound."""
    reasons = []
    for name, r in result.items():
        if name == "worst":
            continue
        if r["n"] == 0:
            reasons.append(f"{name}: empty window, nothing was compared")
        if r["first_divergence"] is not None:
            reasons.append(
                f"{name}: first divergence at position {r['first_divergence']} (chosen token differs)"
            )
        if r["max_abs_dlogprob"] > max_dlogprob:
            reasons.append(
                f"{name}: max |dlogprob| {r['max_abs_dlogprob']:.6g} > bound {max_dlogprob:.6g}"
            )
        if r["kld_mean"] > max_kld:
            reasons.append(
                f"{name}: mean KLD {r['kld_mean']:.6g} > bound {max_kld:.6g}"
            )
    return reasons
