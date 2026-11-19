"""Sizing speed prompts by measured tokens: the largest reference-notes prompt whose count (the served model's own tokenizer) fits a target.

A size used to be a number of reference facts, and the harness assumed about 14.6 tokens per fact; on Flash-Next's tokenizer a fact is
about 23 tokens, so a "2300 facts" cell was 53,746 tokens and its metric name lied. Speed cells now name a token target; the prompt is
fitted to it and the metric is labelled with the rounded token count (``ttft_cold@32k``). Old stored run names are not rewritten.
"""

from __future__ import annotations

from collections.abc import Callable

KIB = 1024
MIB = 1024 * KIB
FIRST_GUESS_TOK_PER_FACT = 14  # only the starting point of the search: every count below is the tokenizer's own
CLOSE_ENOUGH = 64  # tokens: the proportional correction stops once the count is this near the target


def fmt_tokens(n: int) -> str:
    """The metric label of a token count: 32768 -> ``32k``, 131072 -> ``128k``, 1048576 -> ``1m``; below 1000 the count itself."""
    if n >= MIB:
        return f"{round(n / MIB)}m"
    if n >= 1000:
        return f"{round(n / KIB)}k"
    return str(n)


def parse_tokens(tag: str) -> int:
    """The token count of a metric label (``32k``, ``1m``, or a plain count such as the old fact-sized ``2300``). ValueError otherwise."""
    t = tag.strip().lower()
    if t[-1:] in ("k", "m") and t[:-1].isdigit():
        return int(t[:-1]) * (KIB if t[-1] == "k" else MIB)
    if t.isdigit():
        return int(t)
    raise ValueError(f"not a token count: {tag!r}")


def fit(
    target: int, count: Callable[[str], int], make: Callable[[int], str]
) -> tuple[int, str, int]:
    """(n, text, tokens): the largest n with ``count(make(n)) <= target``, found with the tokenizer's own count.

    ``make(n)`` builds the prompt of n reference facts; a count is non-decreasing in n for that text. The search guesses n from the
    old estimate, corrects it proportionally on the measured count, then brackets and bisects, so it takes about ten counts (each a
    request to the served model). ValueError when even one fact does not fit."""
    if target < 1:
        raise ValueError("a token target must be positive")
    memo: dict[int, int] = {}

    def c(n: int) -> int:
        if n not in memo:
            memo[n] = int(count(make(n)))
        return memo[n]

    if c(1) > target:
        raise ValueError(
            f"a token target of {target} is below one reference fact ({c(1)} tokens)"
        )
    n = max(1, target // FIRST_GUESS_TOK_PER_FACT)
    for _ in range(4):  # proportional correction: the notes are close to linear in n
        v = c(n)
        if v <= target and target - v <= CLOSE_ENOUGH:
            break
        n = max(1, n * target // max(v, 1))
    if c(n) <= target:
        lo, step, hi = n, 1, n + 1
        while c(hi) <= target:
            lo, hi, step = hi, hi + step, step * 2
    else:
        hi, step, lo = n, 1, n - 1
        while lo > 1 and c(lo) > target:
            hi, lo, step = lo, max(1, lo - step), step * 2
    while hi - lo > 1:  # invariant: c(lo) <= target < c(hi)
        mid = (lo + hi) // 2
        if c(mid) <= target:
            lo = mid
        else:
            hi = mid
    return lo, make(lo), c(lo)
