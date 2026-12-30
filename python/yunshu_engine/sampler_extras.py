"""Per-request DRY penalty (a logits processor) and the mirostat v2 draw of a row (arithmetic in ``sampler_math``).

DRY reads the whole row context (prompt + generated), so a row that carries it decodes one token a step through
``RoundDriver._processed`` and never drafts (``windowable`` refuses a processor it does not know). Mirostat keeps
``mu`` per row: the row leaves the position-keyed sampler (``keyed_sampling.supports``) and draws on the host.
"""

from __future__ import annotations

from collections.abc import Sequence

import mlx.core as mx
import numpy as np

from . import sampler_math


class DryProcessor:
    """``logits[t] -= multiplier * base ** (match - allowed_length)`` for tokens that would extend a repeat."""

    def __init__(
        self,
        multiplier: float,
        base: float = 1.75,
        allowed_length: int = 2,
        breakers: Sequence[int] = (),
        last_n: int = -1,
    ):
        self.multiplier = float(multiplier)
        self.base = float(base)
        self.allowed_length = int(allowed_length)
        self.breakers = tuple(int(b) for b in breakers)
        self.last_n = int(last_n)
        self._index: sampler_math.DryIndex | None = None

    def _sync(self, tokens) -> sampler_math.DryIndex:
        """The row's indexed context, grown by the tokens appended since the last call (the driver hands the
        whole growing context every step); a context that is not an extension of it is re-indexed."""
        idx = self._index
        if hasattr(tokens, "tolist"):
            n = int(tokens.shape[0])
            have = len(idx) if idx is not None else 0
            if (
                idx is not None
                and 0 < have <= n
                and (int(tokens[have - 1].item()) == idx.ids[-1])
            ):
                idx.extend(tokens[have:].tolist())
                return idx
            ids = tokens.tolist()
        else:
            ids = list(tokens)
        idx = self._index = sampler_math.DryIndex()
        idx.extend(ids)
        return idx

    def __call__(self, tokens, logits: mx.array) -> mx.array:
        return self._apply(self._sync(tokens), logits)

    def follow_context(self, context: list[int], logits: mx.array) -> mx.array:
        """A later step: the index grows by the tokens committed since the last call (several when a step was
        skipped, e.g. thinking-budget forced tokens), so the driver does not rebuild the whole prompt +
        generated array every token. A context shorter than the index (a different row) re-indexes."""
        idx = self._index
        if idx is None or len(idx) > len(context):
            idx = self._index = sampler_math.DryIndex()
            idx.extend(context)
        else:
            idx.extend(context[len(idx) :])
        return self._apply(idx, logits)

    def _apply(self, idx: sampler_math.DryIndex, logits: mx.array) -> mx.array:
        pen = idx.penalties(
            self.multiplier,
            self.base,
            self.allowed_length,
            self.breakers,
            last_n=self.last_n,
        )
        vocab = logits.shape[-1]
        pen = {t: v for t, v in pen.items() if 0 <= t < vocab}
        if not pen:
            return logits
        idx = mx.array(list(pen), dtype=mx.int32)  # type: ignore[assignment]  # the parameter idx is the DryIndex; this rebinds the name to the penalty index array
        vals = mx.array(list(pen.values()), dtype=mx.float32).astype(logits.dtype)
        return logits.at[..., idx].subtract(vals)


def dry_breaker_ids(tokenizer, breakers: Sequence[str]) -> list[int]:
    """The first token of each breaker string (llama.cpp's choice); a string that encodes to nothing is dropped."""
    out: list[int] = []
    for text in breakers:
        enc = tokenizer.encode(text, add_special_tokens=False)
        if enc:
            out.append(int(enc[0]))
    return out


def mirostat_draw(state: sampler_math.MirostatV2, logprobs: mx.array) -> mx.array:
    """One token ``[1]`` from a ``[1, V]`` temperature-scaled row (one device read)."""
    row = logprobs.astype(mx.float32).reshape(-1)
    values = np.array(row)
    if not np.isfinite(values).any():
        # Its ordinary token read must quarantine this row. Do not let numpy's
        # empty max / invalid categorical probability raise across its peers,
        # and do not advance adaptive state on a distribution that cannot draw.
        from .round_driver.finite import NONFINITE_TOKEN

        return mx.array([NONFINITE_TOKEN], dtype=mx.int32)
    tok = state.pick(values)
    return mx.array([tok], dtype=mx.uint32)
