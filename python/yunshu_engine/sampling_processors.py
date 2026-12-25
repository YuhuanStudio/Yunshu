"""Logits processors for the VLM text runner: constraint, fp32 readout, bias, custom and token mask.

Each one follows the runner's per-row protocol (``__call__`` for the first token,
``process_last_token`` after each sampled token); see ``batch_runner``.
"""

from __future__ import annotations

from typing import Any, cast

import mlx.core as mx

from . import engagement
from .constraint_eos import GrammarDeadEndError


class ConstraintProcessor:
    """Adapt a Yunshu grammar/JSON constraint to the runner's logits-processor protocol.

    The runner calls ``__call__`` for the first token (prompt stage) and
    ``process_last_token`` for every later step with the token it just sampled,
    so the constraint advances before masking the next distribution.
    """

    def __init__(self, constraint: Any, tokenizer: Any):
        from .json_schema import apply_json_constraint

        self._constraint = constraint
        self._tokenizer = tokenizer
        self._apply = apply_json_constraint
        self._generated: list[int] = []
        self._ahead = 0  # tokens taken by a step that failed: they come once more
        # Shared batch rows set ``isolate``: a dead end is recorded in ``fault`` (the runner
        # fails this one request) instead of raising out of the whole batch step.
        self.isolate = False
        self.fault: BaseException | None = None

    def _mask(self, logits: mx.array) -> mx.array:
        try:
            return self._mask_row(logits)
        except GrammarDeadEndError as exc:
            if not self.isolate:
                raise
            self.fault = exc
            return logits

    def _mask_row(self, logits: mx.array) -> mx.array:
        fast = getattr(self._constraint, "allowed_mask", None)
        if fast is not None:
            mask = fast(self._tokenizer, logits.shape[-1])
            if mask is not None:
                if not getattr(self, "_mask_counted", False):
                    self._mask_counted = True  # once per request, not per token
                    engagement.count("grammar_mask_fast")
                return mx.where(mask, logits, mx.array(float("-inf"), logits.dtype))
        allowed = self._constraint.get_allowed_tokens(self._tokenizer, self._generated)
        if not allowed:
            raise GrammarDeadEndError("Grammar constraint has no valid next token")
        return cast(mx.array, self._apply(logits, allowed))

    def __call__(self, tokens: mx.array, logits: mx.array) -> mx.array:
        return self._mask(logits)

    def restart(self, fed) -> None:
        """Go on after ``fed`` generated tokens (``round_driver/recovery.py``). The constraint itself cannot go back, so
        what it has taken beyond them is not fed to it a second time."""
        self._ahead = max(0, len(self._generated) - len(fed))

    def process_last_token(self, token: int, logits: mx.array) -> mx.array:
        if self._ahead:
            self._ahead -= 1
            return self._mask(logits)
        token = int(token)
        self._generated.append(token)
        if hasattr(self._constraint, "advance_token"):
            self._constraint.advance_token(token)
        else:
            self._constraint.advance(self._tokenizer.decode([token]))
        return self._mask(logits)


class Fp32LogitsProcessor:
    """Upcast logits to float32 so reported logprobs are exact.

    ``logprobs = logits - logsumexp(logits)`` is computed in the model's dtype. In bf16
    the logsumexp is rounded to about 0.1, so a near-certain token reads exactly 0.0
    while its alternatives read -4.25 in the same row. Appended last, only for requests
    that ask for logprobs (those already leave the fused greedy step).
    """

    pipelinable = True  # an elementwise cast: nothing from the host (round_driver.pipelinable_only)

    def restart(self, fed) -> None:
        """No state (``round_driver/recovery.py``)."""

    def __call__(self, tokens: mx.array, logits: mx.array) -> mx.array:
        return logits.astype(mx.float32)

    def process_last_token(self, token: int, logits: mx.array) -> mx.array:
        return logits.astype(mx.float32)


class LogitBiasProcessor:
    """``logits[:, t] += bias[t]`` for the in-range ids only.

    mlx-lm's own bias closure scatters every key it is given, so a user id of ``-1`` wrapped
    to the LAST vocabulary entry (biasing a token nobody asked about) and one past the head
    was left to the scatter's undefined behaviour; OpenAI ignores ids outside the
    vocabulary and the text path does too (4634f98). In-range ids run the identical
    ``at[...].add`` scatter, so their logits are unchanged bit for bit. Stateless and
    context-free: safe for speculative verify rows and shared-batch rows alike.
    """

    context_free = True
    pipelinable = True  # a constant add: the row keeps its queued next step (round_driver.pipelinable_only)
    # the bias is a constant per id: a speculative window applies it to every row
    # (``pure_at``), as a plain row does, so a row that carries it still drafts
    is_static = True

    def pure_at(self, generated: int, logits: mx.array) -> mx.array:
        return self(None, logits)

    def __init__(self, biases: dict[int, float]):
        self._biases = {int(k): float(v) for k, v in biases.items()}
        self._vocab = -1
        self._scatter: tuple[mx.array, mx.array] | None = None

    def __call__(self, tokens, logits: mx.array) -> mx.array:
        vocab = logits.shape[-1]
        if vocab != self._vocab:
            self._vocab = vocab
            ids = [t for t in self._biases if 0 <= t < vocab]
            self._scatter = (
                (mx.array(ids), mx.array([self._biases[t] for t in ids]))
                if ids
                else None
            )
        if self._scatter is None:
            return logits
        return logits.at[..., self._scatter[0]].add(self._scatter[1])


class CustomLogitsProcessor:
    """A caller-supplied logits processor in the vLLM convention ``(token_ids: list[int], logits) -> logits``
    (python API only; the HTTP validators do not accept one). The driver hands its processors the row's whole
    token context (prompt + generated) as an array, mlx-lm's convention; this adapts it. It reads the token
    history, so a row that carries one decodes one token per round (never drafts), and it is called once per
    token with the row's own ``[1, V]`` logits, so solo == concurrent."""

    def __init__(self, fn: Any):
        if not callable(fn):
            raise ValueError("logits_processors entries must be callable")
        self._fn = fn
        self._ids: list[int] | None = None

    def __call__(self, tokens: Any, logits: mx.array) -> mx.array:
        self._ids = [int(t) for t in tokens.tolist()]
        return cast(mx.array, self._fn(list(self._ids), logits))

    def follow_context(self, context: list[int], logits: mx.array) -> mx.array:
        """A later step: the host list grows by the tokens committed since the last call (several when a step
        was skipped), with no whole-context device array per token. ``fn`` gets its own copy of the list, so
        keeping or changing it cannot corrupt the history."""
        ids = self._ids
        if ids is None or len(ids) > len(context):
            ids = self._ids = [int(t) for t in context]
        else:
            ids.extend(int(t) for t in context[len(ids) :])
        return cast(mx.array, self._fn(list(ids), logits))


class TokenMaskProcessor:
    """suppress_tokens / min_tokens / ignore_eos / top-nσ as one per-row
    logits processor (first token via ``__call__``, later tokens via
    ``process_last_token``, counting only generated tokens)."""

    # a pure function of the draw's index and the logits (min_tokens counts draws, which the driver makes in order, one per step,
    # whether the step is queued ahead or not): the row keeps its queued next step (round_driver.pipelinable_only)
    pipelinable = True

    def __init__(
        self,
        *,
        suppress: list[int] | None = None,
        eos_ids: list[int] | None = None,
        min_tokens: int = 0,
        ignore_eos: bool = False,
        top_n_sigma: float = 0.0,
    ):
        self._suppress = mx.array(sorted(set(suppress or [])), dtype=mx.int32)
        self._eos = mx.array(sorted(set(eos_ids or [])), dtype=mx.int32)
        self._min_tokens = int(min_tokens or 0)
        self._ignore_eos = bool(ignore_eos)
        self._n_sigma = float(top_n_sigma or 0.0)
        self._generated = 0
        self._block_cache: dict[tuple[int, int], mx.array] = {}

    @property
    def is_static(self) -> bool:
        """The mask does not depend on how many tokens were generated or on the logits
        (``suppress_tokens`` and ``ignore_eos`` only): a pure ban of a fixed id set."""
        return not self._min_tokens and not self._n_sigma

    def always_banned(self) -> frozenset[int]:
        """Ids this processor bans on every step (the fixed ban of a static mask)."""
        ids = set(cast(list[int], self._suppress.tolist()))
        if self._ignore_eos:
            ids.update(cast(list[int], self._eos.tolist()))
        return frozenset(ids)

    @staticmethod
    def active(**kw) -> bool:
        return bool(
            kw.get("suppress")
            or kw.get("min_tokens")
            or kw.get("ignore_eos")
            or kw.get("top_n_sigma")
        )

    def _block(self, ids: mx.array, vocab: int) -> mx.array:
        # The id set is fixed for the request, so the (vocab,) bool mask is built once
        # per vocab width instead of zeros + scatter on every decoded token.
        key = (id(ids), vocab)
        cached = self._block_cache.get(key)
        if cached is None:
            # ids outside [0, vocab) are ignored (a negative one would wrap onto the tail)
            keep = [t for t in cast(list[int], ids.tolist()) if 0 <= t < vocab]
            cached = mx.zeros((vocab,), dtype=mx.bool_)
            if keep:
                cached = cached.at[mx.array(keep, dtype=mx.int32)].add(True)
            self._block_cache[key] = cached
        return cached

    def _mask(self, logits: mx.array, generated: int | None = None) -> mx.array:
        # Functional (never writes into the caller's logits).
        generated = self._generated if generated is None else generated
        neg = mx.array(float("-inf"), logits.dtype)
        vocab = logits.shape[-1]
        if self._suppress.size:
            logits = mx.where(self._block(self._suppress, vocab), neg, logits)
        if self._eos.size and (self._ignore_eos or generated < self._min_tokens):
            logits = mx.where(self._block(self._eos, vocab), neg, logits)
        if self._n_sigma > 0:
            top = mx.max(logits, axis=-1, keepdims=True)
            finite = mx.where(mx.isinf(logits), top, logits)
            sigma = mx.sqrt(mx.var(finite, axis=-1, keepdims=True))
            logits = mx.where(logits < top - self._n_sigma * sigma, neg, logits)
        return logits

    def __call__(self, tokens: mx.array, logits: mx.array) -> mx.array:
        return self._mask(logits)

    def process_last_token(self, token: int, logits: mx.array) -> mx.array:
        self._generated += 1
        return self._mask(logits)

    def pure_at(self, generated: int, logits: mx.array) -> mx.array:
        """The mask after ``generated`` ``process_last_token`` calls, without counting (a
        speculative window applies it to every row, then ``advance`` by what committed)."""
        return self._mask(logits, generated)

    def restart(self, fed) -> None:
        """Count anew after a failed step (``round_driver/recovery.py``)."""
        self._generated = len(fed)

    def advance(self, n: int) -> None:
        self._generated += int(n)
