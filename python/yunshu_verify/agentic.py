"""Teacher-forced agentic transcript replay (M12): pure helpers, no server.

A transcript is an OpenAI-format conversation (``corpora/agentic.json``). Every assistant message is one *turn*: the model is given
everything before it and scored on the gold assistant tokens (tool call or final text) by ONE prompt-logprobs forward, so there is no
generation and no sampling noise. ``gold_span`` finds those tokens from two tokenizations of the engine's own chat template;
``score_turn`` reads their logprobs and top-k rows; ``trunc_kld`` is the KL between two arms' top-k distributions at a gold position.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

CORPUS = Path(__file__).resolve().parent / "corpora" / "agentic.json"


def load_corpus(path: Path = CORPUS) -> dict:
    c: dict = json.loads(path.read_text())
    if not (c.get("tools") and c.get("transcripts") and c.get("grammar")):
        raise ValueError("corpus needs tools, transcripts and grammar")
    return c


def turns(messages: list[dict]) -> list[int]:
    """Indices of the assistant messages that follow at least one non-system message."""
    out = []
    for i, m in enumerate(messages):
        if m.get("role") == "assistant" and any(
            x.get("role") != "system" for x in messages[:i]
        ):
            out.append(i)
    return out


def is_tool_turn(message: dict) -> bool:
    return bool(message.get("tool_calls"))


def gold_span(prefix_ids: list[int], full_ids: list[int]) -> tuple[int, int]:
    """``(start, end)`` of the gold assistant tokens inside the full rendering; the prefix rendering (with the generation prompt) must be
    a true token prefix of it, else the template does not round-trip this turn and the cell fails closed."""
    n = len(prefix_ids)
    if n >= len(full_ids) or full_ids[:n] != prefix_ids:
        raise ValueError(
            "the chat template does not render the gold turn as a continuation of the prompt (not a token prefix)"
        )
    return n, len(full_ids)


def score_turn(
    rows: list[dict | None], full_ids: list[int], start: int, end: int
) -> dict:
    """Per-token gold logprob and top-k rows for ``full_ids[start:end]``; every row must carry the token it claims."""
    if len(rows) < end:
        raise ValueError(f"prompt_logprobs has {len(rows)} rows, need {end}")
    lps, tops = [], []
    for pos in range(start, end):
        r = rows[pos]
        if not isinstance(r, dict) or r.get("token_id") != full_ids[pos]:
            raise ValueError(f"prompt_logprobs row {pos} is not token {full_ids[pos]}")
        lp = r.get("logprob")
        if not isinstance(lp, (int, float)) or math.isnan(lp):
            raise ValueError(f"prompt_logprobs row {pos} has no logprob")
        lps.append(round(float(lp), 6))
        tops.append(
            [
                [int(t["token_id"]), round(float(t["logprob"]), 6)]
                for t in (r.get("top_logprobs") or [])
            ]
        )
    return {"lp": lps, "top": tops}


def trunc_kld(base_top: list[list], cand_top: list[list]) -> float:
    """KL(base || cand) over the base top-k tokens, both renormalised on that set; a token missing from the candidate's top-k gets the
    candidate's smallest listed logprob (a floor, so the number is an upper-leaning estimate and exactly 0 for identical rows)."""
    if not base_top or not cand_top:
        raise ValueError("top-k rows are empty")
    cand = {t: lp for t, lp in cand_top}
    floor = min(cand.values())
    pb = [(t, math.exp(lp)) for t, lp in base_top]
    zb = sum(p for _, p in pb)
    qs = [math.exp(cand.get(t, floor)) for t, _ in pb]
    zq = sum(qs)
    return max(
        0.0,
        sum(
            (p / zb) * math.log((p / zb) / (q / zq))
            for (_, p), q in zip(pb, qs, strict=True)
        ),
    )


def summarize(turn: dict) -> dict:
    lp = turn["lp"]
    return {
        "sum_lp": round(sum(lp), 6),
        "mean_lp": round(sum(lp) / len(lp), 6),
        "n": len(lp),
    }


LP_TOL = 0.005  # nats per gold token (mean): bf16 ulp at lp~0.4 is 0.002; the M12 kernel A/B (Flash-Next, 26 turn cells) measured max |dlp| 0.0 and kld 0.0, so the noise floor is exactly zero
KLD_TOL = 0.001  # nats per gold token (mean truncated KL); same measurement (0.0)


def compare(
    base: dict, cand: dict, lp_tol: float = LP_TOL, kld_tol: float = KLD_TOL
) -> dict:
    """Per-turn mean gold-logprob delta and mean top-k KLD base -> cand, plus the grammar validity rates. ``moved`` names every turn over a
    tolerance and a grammar rate that fell; a turn present in one arm only is ``missing`` (fail closed)."""
    moved, missing = [], []
    nums: dict = {"turns": {}, "grammar": {}}
    bt, ct = base.get("turns", {}), cand.get("turns", {})
    for k in sorted(set(bt) | set(ct)):
        if k not in bt or k not in ct:
            missing.append(k)
            continue
        b, c = bt[k], ct[k]
        if len(b["lp"]) != len(c["lp"]):
            missing.append(f"{k} (gold length {len(b['lp'])} vs {len(c['lp'])})")
            continue
        d = [x - y for x, y in zip(c["lp"], b["lp"], strict=True)]
        mean_d = sum(d) / len(d)
        kld = sum(
            trunc_kld(x, y) for x, y in zip(b["top"], c["top"], strict=True)
        ) / len(d)
        nums["turns"][k] = {
            "kind": b.get("kind"),
            "mean_delta_lp": round(mean_d, 6),
            "max_abs_delta_lp": round(max(abs(x) for x in d), 6),
            "mean_kld": round(kld, 6),
        }
        if abs(mean_d) > lp_tol:
            moved.append(
                f"{k}: mean gold logprob moved {mean_d:+.4f} nats/token (> {lp_tol})"
            )
        if kld > kld_tol:
            moved.append(f"{k}: mean top-k KLD {kld:.4f} nats/token (> {kld_tol})")
    gb, gc = base.get("grammar_valid"), cand.get("grammar_valid")
    nums["grammar"] = {"base": gb, "cand": gc}
    if gb is None or gc is None:
        missing.append("grammar_valid")
    elif gc < gb:
        moved.append(f"grammar validity fell {gb:.3f} -> {gc:.3f}")
    return {
        "ok": not moved and not missing,
        "moved": moved,
        "missing": missing,
        "numbers": nums,
    }
