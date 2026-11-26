"""Reference arithmetic of the per-request typical-p, DRY and mirostat v2 samplers (numpy only).

Follows llama.cpp's algorithms so the request fields mean what they mean there:

- typical-p (``llama_sampler_typical``): rank tokens by ``|-log p - H|`` (``H`` = the entropy of the
  distribution), keep them in that order until the kept mass passes ``typical_p``, at least one.
- DRY (``llama_sampler_dry``): "don't repeat yourself". For each earlier occurrence of the last token, the
  length of the suffix of the context that repeats there is the match length of the token that followed
  it; a candidate whose match length reaches ``allowed_length`` loses
  ``multiplier * base ** (length - allowed_length)`` from its logit. A sequence breaker ends a match and
  suppresses the penalty when it is the last token.
- mirostat v2 (``llama_sampler_mirostat_v2``): drop tokens whose surprise ``-log2 p`` exceeds ``mu``,
  renormalise, draw, then ``mu -= eta * (surprise(chosen) - tau)`` (llama.cpp measures the surprise on the
  renormalised distribution).

The engine's mlx code (``keyed_sampling.typical_filter``, ``sampler_extras``) is checked against these.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np

# llama.cpp's default breaker strings; the engine turns each into its first token id
DEFAULT_DRY_BREAKERS = ("\n", ":", '"', "*")
_FLOAT_MAX_LOG = math.log(3.4028235e38)


def typical_keep(logprobs: np.ndarray, typical_p: float) -> np.ndarray:
    """Boolean mask ``[V]`` of the tokens typical-p keeps (``-inf`` entries are never kept)."""
    row = np.asarray(logprobs, dtype=np.float64)
    finite = np.isfinite(row)
    shifted = row - row[finite].max()
    probs = np.where(finite, np.exp(shifted), 0.0)
    probs = probs / probs.sum()
    logp = np.where(finite, np.log(np.where(finite, probs, 1.0)), 0.0)
    entropy = -float((probs * logp).sum())
    score = np.where(finite, np.abs(-logp - entropy), np.inf)
    order = np.argsort(score, kind="stable")
    before = np.cumsum(probs[order]) - probs[order]
    keep_sorted = (before <= typical_p) & finite[order]
    keep_sorted[0] = True
    keep = np.zeros(row.shape, dtype=bool)
    keep[order] = keep_sorted
    return keep & finite


def dry_penalties(
    context: Sequence[int],
    multiplier: float,
    base: float,
    allowed_length: int,
    breakers: Iterable[int] = (),
    *,
    last_n: int = -1,
) -> dict[int, float]:
    """``{token id: penalty}`` to subtract from the next token's logits (empty when none applies)."""
    if multiplier == 0.0 or base <= 0.0:
        return {}
    ctx = list(context)
    if last_n > 0:
        ctx = ctx[-last_n:]
    n = len(ctx)
    if n < 2:
        return {}
    brk = frozenset(int(b) for b in breakers)
    last = ctx[-1]
    if last in brk:
        return {}
    # longest match worth tracking: base ** (length - allowed) must stay finite as a float
    cap = (
        int(_FLOAT_MAX_LOG / math.log(base)) + int(allowed_length) if base > 1.0 else n
    )
    longest: dict[int, int] = {}
    for i in range(
        n - 2, -1, -1
    ):  # an earlier occurrence of the last token, with a token after it
        if ctx[i] != last:
            continue
        length = 1
        while (
            length < cap
            and i - length >= 0
            and ctx[i - length] == ctx[n - 1 - length]
            and ctx[n - 1 - length] not in brk
        ):
            length += 1
        nxt = ctx[i + 1]
        if length > longest.get(nxt, 0):
            longest[nxt] = length
    out: dict[int, float] = {}
    for tok, length in longest.items():
        if length >= allowed_length:
            out[tok] = float(multiplier * base ** (length - allowed_length))
    return out


class DryIndex:
    """The context of one row with a token -> positions index, grown a token at a time: ``penalties`` equals
    ``dry_penalties`` on the same context. Only a match of at least ``allowed_length`` tokens is penalized, so
    for ``allowed_length`` >= 2 the walk starts from an index of the ``allowed_length``-grams (the positions
    where the last ``allowed_length`` tokens occurred before) and extends only those; the cost of a step is
    the number of real matches and their length, not the number of occurrences of the last token."""

    def __init__(self) -> None:
        self.ids: list[int] = []
        self.pos: dict[int, list[int]] = {}
        self._gram_n = 0  # gram length of ``_grams`` (0: not built)
        self._grams: dict[tuple[int, ...], list[int]] = {}
        self._gram_done = 0  # positions < this are in ``_grams``

    def __len__(self) -> int:
        return len(self.ids)

    def extend(self, tokens: Iterable[int]) -> None:
        ids, pos = self.ids, self.pos
        for t in tokens:
            t = int(t)
            pos.setdefault(t, []).append(len(ids))
            ids.append(t)

    def penalties(
        self,
        multiplier: float,
        base: float,
        allowed_length: int,
        breakers: Iterable[int] = (),
        *,
        last_n: int = -1,
    ) -> dict[int, float]:
        if multiplier == 0.0 or base <= 0.0:
            return {}
        ids = self.ids
        total = len(ids)
        start = max(0, total - last_n) if last_n > 0 else 0
        n = total - start
        if n < 2:
            return {}
        brk = frozenset(int(b) for b in breakers)
        last = ids[-1]
        if last in brk:
            return {}
        cap = (
            int(_FLOAT_MAX_LOG / math.log(base)) + int(allowed_length)
            if base > 1.0
            else n
        )
        longest: dict[int, int] = {}
        gram = int(allowed_length)
        if gram >= 2:
            if n < gram or any(ids[total - 1 - k] in brk for k in range(1, gram)):
                return {}  # no match of ``allowed_length`` can end here
            if gram != self._gram_n:
                self._gram_n, self._grams, self._gram_done = gram, {}, 0
            grams = self._grams
            for j in range(max(self._gram_done, gram - 1), total):
                grams.setdefault(tuple(ids[j - gram + 1 : j + 1]), []).append(j)
            self._gram_done = total
            occ = grams[tuple(ids[total - gram :])]
            first = gram
        else:
            occ = self.pos[last]
            first = 1
        for k in range(len(occ) - 2, -1, -1):  # earlier occurrences, newest first
            i = occ[k]
            if i - first + 1 < start:
                break
            length = first
            while (
                length < cap
                and i - length >= start
                and ids[i - length] == ids[total - 1 - length]
                and ids[total - 1 - length] not in brk
            ):
                length += 1
            nxt = ids[i + 1]
            if length > longest.get(nxt, 0):
                longest[nxt] = length
        out: dict[int, float] = {}
        for tok, length in longest.items():
            if length >= allowed_length:
                out[tok] = float(multiplier * base ** (length - allowed_length))
        return out


class MirostatV2:
    """One row's mirostat v2 state (``mu``) and its draw; the arithmetic of llama.cpp."""

    def __init__(self, tau: float, eta: float, seed: int | None = None):
        self.tau = float(tau)
        self.eta = float(eta)
        self.mu = 2.0 * self.tau
        self.rng = np.random.default_rng(seed)

    def pick(self, logprobs: np.ndarray) -> int:
        """Draw one token from a row of (temperature-scaled) log-probabilities and update ``mu``."""
        row = np.asarray(logprobs, dtype=np.float64)
        finite = np.isfinite(row)
        probs = np.where(finite, np.exp(row - row[finite].max()), 0.0)
        probs /= probs.sum()
        order = np.argsort(-probs, kind="stable")
        sp = probs[order]
        surprise = np.where(sp > 0, -np.log2(np.where(sp > 0, sp, 1.0)), np.inf)
        keep = int(
            np.searchsorted(surprise > self.mu, True)
        )  # tokens before the first too-surprising one
        keep = max(keep, 1)
        kept = sp[:keep] / sp[:keep].sum()
        j = int(self.rng.choice(keep, p=kept))
        observed = -math.log2(float(kept[j]))
        self.mu -= self.eta * (observed - self.tau)
        return int(order[j])
