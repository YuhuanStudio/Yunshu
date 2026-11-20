"""``declp``: the decode logprob of every generated token against its prefill logprob (M32, vLLM ``test_decode_logprobs_match_prefill_logprobs``).

For each length in ``lengths``: one greedy decode of the fixed prompt with ``logprobs`` gives, per generated position, the logprob the decode
forward assigned; ONE ``prompt_logprobs`` forward over prompt + generated text gives the prefill forward's. The cell records the per-position
|decode - prefill| profile (``profile``, binned) and fails closed on misalignment (a re-tokenization that changes the count). It has NO absolute
pass threshold: the gap is expected (row-invariant verify kernels vs the prefill GEMM) and is a recorded baseline per model and commit; an A/B
judges the cand - base change of the profile (``compare_profiles``, bit-equal by default). ``tol`` is an optional sanity bound for a lone run.

    [cell.declp_code]
    kind = "declp"
    prompt = "..."
    lengths = [48, 512, 4096]
"""

from __future__ import annotations

from ..spec import Cell
from . import Ctx, Fail, Outcome, register
from . import _wire as w

PROFILE_BINS = 16  # the stored profile is the per-bin mean and max of |decode - prefill|, so a 4K run stays small and a trend with position is visible


def validate(cell: Cell) -> None:
    p = cell.params
    if not (isinstance(p.get("prompt"), str) and p["prompt"].strip()):
        raise ValueError("declp needs a prompt")
    ls = p.get("lengths", [48])
    if not (
        isinstance(ls, list)
        and ls
        and all(isinstance(n, int) and 2 <= n <= 8192 for n in ls)
    ):
        raise ValueError("lengths is a non-empty list of integers in [2, 8192]")
    if "tol" in p and not (isinstance(p["tol"], (int, float)) and p["tol"] >= 0):
        raise ValueError(
            "tol (optional sanity bound, a structural check only) is a non-negative number"
        )


def profile(deltas: list[float], bins: int = PROFILE_BINS) -> list[dict]:
    """Per-position |decode - prefill| reduced to ``bins`` equal slices: ``[{from, to, mean, max}]``."""
    n = len(deltas)
    out = []
    for b in range(min(bins, n)):
        lo, hi = b * n // min(bins, n), (b + 1) * n // min(bins, n)
        seg = deltas[lo:hi]
        out.append(
            {
                "from": lo,
                "to": hi,
                "mean": round(sum(seg) / len(seg), 6),
                "max": round(max(seg), 6),
            }
        )
    return out


def worst_positions(
    deltas: list[float],
    decode: list[float],
    prefill: list,
    toks: list | None,
    k: int = 5,
) -> list[dict]:
    """The ``k`` positions with the largest gap: position, token string, both logprobs (a one-token outlier like 1.8 nats at 782 can then be
    read as a near-tie or not without another run)."""
    order = sorted(range(len(deltas)), key=lambda i: -deltas[i])[:k]
    return [
        {
            "pos": i,
            "token": (toks[i] if toks and i < len(toks) else None),
            "decode": round(float(decode[i]), 6),
            "prefill": round(float(prefill[i]), 6),
            "delta": deltas[i],
        }
        for i in order
    ]


def compare_profiles(base: dict, cand: dict, eps: float = 0.0) -> dict:
    """A/B judgement: cand - base of the per-position profile at each length. The absolute decode-vs-prefill gap is a recorded baseline,
    never a threshold: a change is a position bin whose mean or max moved by more than ``eps`` (0 = bit-equal, the A/A on 27B gave exactly 0)."""
    moved, nums = [], {}
    for n in sorted(set(base) | set(cand), key=int):
        b, c = base.get(n), cand.get(n)
        if b is None or c is None:
            moved.append(f"length {n}: present on one arm only")
            continue
        if "not_run" in b or "not_run" in c:
            moved.append(
                f"length {n}: not measured ({(b if 'not_run' in b else c)['not_run']})"
            )
            continue
        if len(b["profile"]) != len(c["profile"]) or b["n"] != c["n"]:
            moved.append(f"length {n}: {b['n']} vs {c['n']} generated tokens")
            continue
        worst = 0.0
        for pb, pc in zip(b["profile"], c["profile"], strict=True):
            d = max(abs(pc["mean"] - pb["mean"]), abs(pc["max"] - pb["max"]))
            worst = max(worst, d)
            if d > eps:
                moved.append(
                    f"length {n} positions {pb['from']}-{pb['to']}: mean {pb['mean']} -> {pc['mean']}, max {pb['max']} -> {pc['max']}"
                )
        nums[n] = {
            "n": b["n"],
            "base_max": b["max_delta"],
            "cand_max": c["max_delta"],
            "worst_bin_change": round(worst, 6),
        }
    return {"ok": not moved, "moved": moved, "numbers": nums}


def compare_positions(
    decode: list[float], prefill: list[float | None], tol: float = float("inf")
) -> dict:
    """``{ok, n, max_delta, max_at, first_over, deltas}``; the two lists must have the same length (anything else raises ``ValueError``)."""
    if len(decode) != len(prefill) or not decode:
        raise ValueError(f"decode has {len(decode)} logprobs, prefill {len(prefill)}")
    deltas, first_over, max_delta, max_at = [], None, 0.0, 0
    for i, (d, p) in enumerate(zip(decode, prefill, strict=True)):
        if not isinstance(d, (int, float)) or not isinstance(p, (int, float)):
            raise ValueError(
                f"position {i}: logprob missing (decode {d!r}, prefill {p!r})"
            )
        delta = abs(float(d) - float(p))
        deltas.append(round(delta, 6))
        if delta > max_delta:
            max_delta, max_at = delta, i
        if delta > tol and first_over is None:
            first_over = i
    return {
        "ok": first_over is None,
        "n": len(decode),
        "max_delta": round(max_delta, 6),
        "max_at": max_at,
        "first_over": first_over,
        "deltas": deltas,
    }


def one_length(ctx: Ctx, prompt: str, n_tokens: int, count_only: bool = False) -> dict:
    j = w.post(
        ctx,
        "/v1/completions",
        {
            "model": ctx.vars["model"],
            "prompt": prompt,
            "max_tokens": n_tokens,
            "min_tokens": n_tokens,
            "temperature": 0,
            "logprobs": 1,
        },
    )  # min_tokens: the point has its real length
    ch = j["choices"][0]
    lp = (ch.get("logprobs") or {}).get("token_logprobs")
    if not lp:
        raise Fail("/v1/completions returned no logprobs for the decode")
    produced = (j.get("usage") or {}).get("completion_tokens")
    if isinstance(produced, int) and len(lp) != produced:
        # one logprobs entry per generated token is the API contract (OpenAI): a gap is a dropped report, never an early stop
        raise Fail(
            f"{len(lp)} logprob entries for usage.completion_tokens {produced} (finish_reason {ch.get('finish_reason')}): the API dropped token reports"
        )
    if (
        len(lp) < n_tokens
    ):  # the engine stopped short of the named length: that point does not exist (never a PASS)
        return {
            "not_run": f"{len(lp)} logprobs for {n_tokens} requested tokens (finish_reason {ch.get('finish_reason')}, usage.completion_tokens {(j.get('usage') or {}).get('completion_tokens')}, {len(ch.get('text') or '')} chars)",
            "n": len(lp),
        }
    # the text of the generated tokens as the TOKENS spell them: a reasoning tag token (<think>) is a token with no text in ``text``, so
    # prompt + text would re-tokenize one token short; the logprobs' token strings carry every generated token
    toks = (ch.get("logprobs") or {}).get("tokens")
    gen_text = (
        "".join(toks)
        if isinstance(toks, list) and len(toks) == len(lp)
        else (ch.get("text") or "")
    )
    if count_only:  # a random-weight tiny checkpoint's tokens do not re-tokenize to themselves: only the one-entry-per-token contract is checked
        return {"n": len(lp), "count_only": True}
    n_prompt = len(
        w.post(ctx, "/v1/tokenize", {"prompt": prompt, "add_special_tokens": True}).get(
            "tokens"
        )
        or []
    )
    full = w.post(
        ctx,
        "/v1/completions",
        {
            "model": ctx.vars["model"],
            "prompt": prompt + gen_text,
            "max_tokens": 1,
            "temperature": 0,
            "prompt_logprobs": 0,
        },
    )
    rows = full["choices"][0].get("prompt_logprobs")
    if not rows:
        raise Fail("/v1/completions returned no prompt_logprobs for the prefill")
    tail = rows[n_prompt:]
    if len(tail) != len(lp):
        raise Fail(
            f"generated text re-tokenizes to {len(tail)} tokens, the decode produced {len(lp)}: positions cannot be aligned"
        )
    try:
        r = compare_positions(lp, [(e or {}).get("logprob") for e in tail])
    except ValueError as exc:
        raise Fail(str(exc)) from exc
    return {
        "n": r["n"],
        "max_delta": r["max_delta"],
        "max_at": r["max_at"],
        "mean_delta": round(sum(r["deltas"]) / r["n"], 6),
        "profile": profile(r["deltas"]),
        "worst": worst_positions(
            r["deltas"], lp, [(e or {}).get("logprob") for e in tail], toks
        ),
    }


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    p = cell.params
    tol = p.get(
        "tol"
    )  # optional sanity bound; an A/B judges the cand - base profile, not this value
    ev = {
        str(n): one_length(ctx, p["prompt"], int(n), bool(p.get("count_only")))
        for n in p.get("lengths", [48])
    }
    sink = ctx.notes.get("ab_sink")
    if sink:
        sink(cell.id, ev)
    short = [f"length {n}: {e['not_run']}" for n, e in ev.items() if "not_run" in e]
    bad = [
        f"length {n}: max {e['max_delta']} at position {e['max_at']} > sanity bound {tol}"
        for n, e in ev.items()
        if tol is not None
        and "not_run" not in e
        and not e.get("count_only")
        and e["max_delta"] > float(tol)
    ]
    metrics = [
        {
            "name": f"declp_max_delta_{n}",
            "value": e["max_delta"],
            "unit": "nat",
            "kind": "info",
        }
        for n, e in ev.items()
        if "not_run" not in e and not e.get("count_only")
    ]
    if bad:
        return Outcome("FAIL", bad, metrics=metrics, evidence=ev)
    if short:
        return Outcome("NOT_RUN", short, metrics=metrics, evidence=ev)
    return Outcome(metrics=metrics, evidence=ev)


register("declp", run, validate)
