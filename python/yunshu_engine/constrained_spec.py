# Upstream (derived): Blaizzy/mlx-vlm (MIT) mlx_vlm/speculative/dflash.py @ v0.7.3
# Shared algorithms remain; serving uses the round driver, without a stock-loop installer.
"""Request-local grammar transactions and accepted target probabilities.

The serial processor and speculative verifier share the very same constraint;
walking proposals is a transaction, never a change to the committed grammar.
Only singleton token masks are jumped over: forced bytes can have multiple BPE
tokenizations, so llguidance's byte fast-forward alone is not token-exact.
"""

from __future__ import annotations

import inspect
import logging
from collections import deque
from contextlib import ExitStack, contextmanager
from typing import Any

import mlx.core as mx
import numpy as np

from . import engagement
from .constraint_eos import GrammarDeadEndError
from .tool_call_grammar import apply_bitmask

logger = logging.getLogger(__name__)
_REQUEST: Any = None
_SERIAL_VERIFY = False


def set_request(request: Any) -> None:
    global _REQUEST
    _REQUEST = request


def current_request() -> Any:
    return _REQUEST


def prepare_serial_prefill(gen):
    """Use the same singleton KV representation as ordinary AR prefill."""
    prompt = getattr(gen, "_prompt_batch", None)
    if prompt is None:
        return
    prepare_serial_prompt(prompt)


def prepare_serial_prompt(prompt):
    from mlx_vlm.models.cache import ArraysCache, BatchKVCache, KVCache

    for i, cache in enumerate(prompt.prompt_cache):
        if isinstance(cache, BatchKVCache):
            prompt.prompt_cache[i] = KVCache() if cache.empty() else cache.extract(0)
        elif isinstance(cache, ArraysCache):
            # The batch factory adds an all-zero padding mask even to one row.
            # Native AR has no mask; the masked GDN path can round differently.
            cache.left_padding = None
            cache.lengths = None


def finish_serial_prefill(gen):
    """Convert stock-prefilled KV to the unpadded dense verify representation."""
    from mlx_vlm.models.cache import BatchKVCache, KVCache

    if getattr(gen, "_prompt_batch", None) is not None:
        return
    batch = getattr(gen, "_generation_batch", None)
    if batch is None:
        return
    for i, cache in enumerate(getattr(batch, "prompt_cache", [])):
        if isinstance(cache, KVCache):
            dense = BatchKVCache.merge([cache])
            dense.left_padding = None
            dense.offset = int(cache.offset)
            batch.prompt_cache[i] = dense


def invariant_guide(guide, logprobs=False, processors=()) -> bool:
    """Tool-call and response-format guides (alone or combined) keep the batch-invariant
    arithmetic.

    A guide's mask only restricts the argmax of a row whose logits the invariant kernels
    already make equal in verify and in one-row decode (greedy, no logprobs, no logits
    processors). So such a request decodes, verifies and prefills exactly like an unguided
    one (same kernels, same APC namespace) in speculative and in spec-off decoding alike,
    with the masked rows checked on the chain. Free text under a tool-call guide is
    unmasked and runs the DFlash fast tree (``tree_guide``); a response-format guide masks
    every row and keeps the chain. Logprobs and penalties / bias processors keep the
    serial path."""
    return _invariant_guide_kind(guide) and not logprobs and not processors


def driver_guide(guide, logprobs=False, processors=()) -> bool:
    """The round driver drafts for this guide: an invariant guide kind (tool-call or
    response-format, alone or combined), no logprobs, and processors the driver applies one
    window row at a time (``round_driver.driver.windowable``: token masks, logit bias,
    repetition and frequency / presence penalty); a guided drafting row applies them before
    the guide's mask, as the serial step does."""
    from .round_driver.driver import windowable

    return _invariant_guide_kind(guide) and (not processors or windowable(processors))


def _invariant_guide_kind(guide) -> bool:
    from .reasoning_gate import ThinkGatedGuide
    from .tool_call_grammar import ToolCallGuide

    if isinstance(guide, (ToolCallGuide, ConstraintGuide)):
        return True
    if isinstance(guide, ThinkGatedGuide):
        return _invariant_guide_kind(guide.inner)
    if isinstance(guide, CombinedGuide):
        return all(_invariant_guide_kind(g) for g in guide.guides)
    return False


def masks_every_row(guide) -> bool:
    """A guide that masks every position (a response-format guide, alone or combined). Its row
    drafts a masked chain/tree on the round driver; a tool-call guide masks only inside a call
    and its in-call rows decode plain."""
    from .reasoning_gate import ThinkGatedGuide

    if isinstance(guide, (ConstraintGuide, ThinkGatedGuide)):
        return True
    if isinstance(guide, CombinedGuide):
        return any(masks_every_row(g) for g in guide.guides)
    return False


def take_fault(guide) -> BaseException | None:
    """The fault ``guide`` or a guide inside it recorded, cleared: the caller says where it applies."""
    found = None
    for g in (*getattr(guide, "guides", ()), guide):
        fault = getattr(g, "fault", None)
        if fault is not None:
            found, g.fault = fault, None
    return found


def _visit_tree(guide, toks, kids, out, node: int, path: tuple = ()) -> None:
    try:
        out[node] = guide.mask()
    except GrammarDeadEndError as exc:
        if node:  # a draft led there: nothing below it can be accepted
            out[node] = 0
            guide.dead_paths.add(path)
        else:  # the row's own state: that request fails, the step goes on
            guide.fault = exc
        return
    for child in kids[node]:
        tok = int(toks[child])
        if (out[node, tok >> 5] >> (tok & 31)) & 1:
            saved = guide.checkpoint()
            try:
                guide.feed(tok)
                _visit_tree(guide, toks, kids, out, child, (*path, tok))
            finally:
                guide.restore(saved)


def plan_tree(guide, toks, parents):
    """Per-node token masks ``[nodes, words]`` of a draft tree (``parents[0] == -1`` is the
    pending root; ``toks[0]`` its token). Row ``n`` is the mask of the distribution after the
    path to node ``n``. A node whose token its parent's mask forbids can never be accepted, and
    nothing below it is reached: those rows stay all-allowed. The guide is restored."""
    n = len(toks)
    out = np.full((n, guide.words), -1, dtype=np.int32)
    kids: list[list[int]] = [[] for _ in range(n)]
    for i in range(1, n):
        kids[parents[i]].append(i)

    guide.dead_paths = set()
    _visit_tree(guide, toks, kids, out, 0)
    return out


def tree_guide(guide) -> bool:
    """A guide whose free stretches the DFlash fast tree can run unmasked: a tool-call guide
    alone. A response-format guide masks every row, so its request keeps the chain."""
    from .tool_call_grammar import ToolCallGuide

    return isinstance(guide, ToolCallGuide)


def tree_penalty(request):
    """The request's frequency / presence penalty when it is its only logits processor: the
    DFlash fast tree applies it per window row (``keyed_sampling.tree_target_rows``) with the
    serial arithmetic, so such a request keeps the tree. Any other processor, a guide or
    logprobs keep the chain."""
    from .text_logit_processors import GeneratedTokenPenalty

    if request is None or request.guide is not None or request.logprobs:
        return None
    processors = list(request.processors or [])
    if len(processors) == 1 and isinstance(processors[0], GeneratedTokenPenalty):
        return processors[0]
    return None


def tree_ban(request):
    """The ids a request bans on every step when its only processors are static masks
    (``ignore_eos``, a checkpoint's ``suppress_tokens``): the DFlash fast tree sets them to
    -inf in its target rows (the serial mask, then argmax), so such a request keeps the tree
    instead of the 8-token chain (turn-2 cells send ignore_eos: 59 vs 132 tok/s)."""
    if request is None or request.guide is not None or request.logprobs:
        return None
    processors = list(request.processors or [])
    if not processors:
        return None
    from .batch_runner import static_masks_only

    if not static_masks_only(processors):
        return None
    banned = frozenset().union(*(p.always_banned() for p in processors))
    return banned or None


def tree_logits_ok(request) -> bool:
    """No processors, or only ones the fast tree applies itself (penalty, static ban)."""
    return (
        not request.processors
        or tree_penalty(request) is not None
        or tree_ban(request) is not None
    )


def invariant_request(request) -> bool:
    return request is not None and invariant_guide(
        request.guide, request.logprobs, request.processors
    )


def _restore_serial(value: bool) -> None:
    global _SERIAL_VERIFY
    _SERIAL_VERIFY = value


@contextmanager
def exact_verify(request=None, guide=None):
    """Constrained/logprob rows use serial arithmetic, including non-winning logits.

    Greedy token equality of the ordinary fast verify is insufficient for keyed
    sampling and logprobs. Reuse the existing one-row arithmetic kernel routing;
    leave unqualified requests on their established fast path.
    """
    global _SERIAL_VERIFY
    from .kernels import batch_invariant

    if (
        not batch_invariant.is_installed()
        or (guide is None and not (request and request.processors))
        or not (
            guide is not None or (request and (request.logprobs or request.processors))
        )
        or invariant_guide(
            guide,
            bool(request and request.logprobs),
            bool(request and request.processors),
        )
    ):
        yield
        return
    providers = batch_invariant._STATE["providers"]
    serial = _SERIAL_VERIFY
    with ExitStack() as restore:
        if providers.serial_scope:
            restore.enter_context(providers.serial_scope())
        restore.callback(_restore_serial, serial)
        _SERIAL_VERIFY = True
        if request is not None:
            if not request.serial_verify_rounds:
                logger.info(
                    "Serial target-row verify engaged: row_exact=True invariant=False"
                )
            request.serial_verify_rounds += 1
        yield


class ConstraintGuide:
    """A serial ConstraintProcessor exposed as a transactional bitmask guide."""

    constrained = True

    def __init__(self, processor: Any, vocab_size: int):
        self.processor = processor
        self.vocab_size = vocab_size
        self.words = (vocab_size + 31) // 32
        self.lane_rounds = 0
        self._fast_counted = False
        c = processor._constraint
        self._saved_arg = bool(inspect.signature(c.rollback).parameters)

    def arms(self, token):
        return False

    def _count_fast(self):
        if not self._fast_counted:
            self._fast_counted = True  # once per request, not per token
            engagement.count("grammar_mask_fast")

    def mask(self):
        p = self.processor
        c = p._constraint
        # llguidance's native bitmask is identical to its allowlist, including
        # the serial backend's accepting-state EOS addition.
        if getattr(c, "_matcher", None) is not None:
            import llguidance.numpy as lnp

            from .constraint_eos import normalize_eos_ids

            if c._dead:
                raise GrammarDeadEndError("Grammar constraint has no valid next token")
            self._count_fast()
            out = np.zeros((self.words,), dtype=np.int32)
            if not c._done and not c._matcher.is_stopped():
                # llguidance requires exactly its tokenizer width, while the
                # model head can have padded vocabulary rows. Keep those zero.
                # The tokenizer can be wider than the model head (gemma-3: 262145 ids, 262144 logits), so
                # the matcher fills a buffer of its own width and the model-width prefix is kept.
                wide = np.zeros((1, max(c._words, self.words)), dtype=np.int32)
                lnp.fill_next_token_bitmask(c._matcher, wide[:, : c._words], 0)
                out[:] = wide[0, : self.words]
            if c._done or c._matcher.is_stopped() or c._matcher.is_accepting():
                for tok in normalize_eos_ids(p._tokenizer):
                    out.view(np.uint32)[tok >> 5] |= np.uint32(1 << (tok & 31))
        else:
            fast = getattr(c, "allowed_mask", None)
            mask = fast(p._tokenizer, self.vocab_size) if fast else None
            if mask is None:
                allowed = c.get_allowed_tokens(p._tokenizer, p._generated)
                bits = np.zeros(self.words * 32, dtype=np.uint8)
                bits[allowed] = 1
            else:
                self._count_fast()
                bits = np.zeros(self.words * 32, dtype=np.uint8)
                values = np.asarray(mask, dtype=np.uint8)
                bits[: min(len(values), self.vocab_size)] = values[: self.vocab_size]
            out = np.packbits(bits, bitorder="little").view(np.int32)
        if not np.any(out):
            raise GrammarDeadEndError("Grammar constraint has no valid next token")
        return out

    def checkpoint(self):
        return self.processor._constraint.checkpoint(), len(self.processor._generated)

    def restore(self, saved):
        cp, n = saved
        c = self.processor._constraint
        if self._saved_arg:
            c.rollback(cp)
            discard = getattr(c, "discard_checkpoint", None)
            if discard:
                discard()
        else:
            c.rollback()
        del self.processor._generated[n:]

    def feed(self, token):
        p = self.processor
        p._generated.append(int(token))
        if hasattr(p._constraint, "advance_token"):
            p._constraint.advance_token(int(token))
        else:
            p._constraint.advance(p._tokenizer.decode([int(token)]))
        return True

    def advance(self, tokens):
        for token in tokens:
            self.feed(token)
        return len(tokens)

    def plan(self, drafts, n_pos):
        cp = self.checkpoint()
        out = np.full((n_pos, self.words), -1, dtype=np.int32)
        # draft prefixes after which nothing is valid: the token drawn there is meaningless
        self.dead_paths = set()
        try:
            for i in range(n_pos):
                try:
                    out[i] = self.mask()
                except GrammarDeadEndError:
                    if not i:
                        raise  # the row's own state: ``_draw`` fails that request
                    out[i] = 0  # a draft led there: nothing after it can be accepted
                    self.dead_paths.add(tuple(int(t) for t in drafts[:i]))
                    break
                if i == len(drafts):
                    break
                tok = drafts[i]
                if not (out[i, tok >> 5] >> (tok & 31)) & 1:
                    break
                self.feed(tok)
        finally:
            self.restore(cp)
        return out


class CombinedGuide:
    """Intersect response-format and tool masks without dropping either contract."""

    def __init__(self, text, tool):
        self.guides = (text, tool)
        self.words = text.words
        self.lane_rounds = 0

    # a dead end one of the guides recorded (a forced call) is this guide's: the runner reads it here
    _fault: BaseException | None = None

    @property
    def fault(self) -> BaseException | None:
        inner = (getattr(g, "fault", None) for g in self.guides)
        return self._fault or next((f for f in inner if f is not None), None)

    @fault.setter
    def fault(self, exc: BaseException) -> None:
        self._fault = exc

    @property
    def constrained(self):
        return any(g.constrained for g in self.guides)

    def arms(self, token):
        return any(getattr(g, "arms", lambda t: False)(token) for g in self.guides)

    def mask(self):
        out = np.full(self.words, -1, dtype=np.int32)
        for g in self.guides:
            row = g.mask()
            if row is not None:
                out &= row
        if not np.any(out):
            raise GrammarDeadEndError("Grammar constraint has no valid next token")
        return out

    def checkpoint(self):
        return [g.checkpoint() for g in self.guides]

    def restore(self, cp):
        for g, saved in zip(self.guides, cp, strict=True):
            g.restore(saved)

    def feed(self, token):
        return all([g.feed(token) for g in self.guides])

    def advance(self, tokens):
        for i, token in enumerate(tokens):
            arms = any(getattr(g, "arms", lambda t: False)(token) for g in self.guides)
            self.feed(token)
            if arms:
                return i + 1
        return len(tokens)

    def plan(self, drafts, n_pos):
        return ConstraintGuide.plan(self, drafts, n_pos)


def forced_tokens(
    guide: Any, limit: int, stop_tokens=(), *, before_boundary=False
) -> list[int]:
    """Return a singleton-token prefix without advancing the live guide."""
    if guide is None or not guide.constrained:
        return []
    cp = guide.checkpoint()
    out = []
    probes = [g for g in getattr(guide, "guides", (guide,)) if hasattr(g, "_planning")]
    for g in probes:
        g._planning += 1
    try:
        for _ in range(limit):
            row = guide.mask()
            if row is None:
                break
            # Count bits without expanding an entire vocabulary-sized mask.
            words = np.asarray(row, dtype=np.int32).view(np.uint32)
            nonzero = np.flatnonzero(words)
            if len(nonzero) != 1:
                break
            word = int(words[nonzero[0]])
            if word & (word - 1):
                break
            token = int(nonzero[0]) * 32 + word.bit_length() - 1
            arms = guide.arms(token)
            if before_boundary and (arms or token in stop_tokens):
                break
            out.append(token)
            if (
                not guide.feed(token)
                or not guide.constrained
                or arms
                or token in stop_tokens
            ):
                break
    finally:
        guide.restore(cp)
        for g in probes:
            g._planning -= 1
    request = current_request()
    if len(out) >= 2 and request is not None:
        request.forced_windows += 1
        if request.forced_windows == 1:
            logger.info("Forced-token verify window engaged: %d drafts", len(out))
    return out


def normalize_rows(logits, *, normalizers=None):
    """``logits`` [1, T, V] through ``blocks.head.row_logprobs``: serial [1, V] reductions at each position, bf16 rounding included."""
    from .blocks.head import row_logprobs

    return row_logprobs(logits[0], normalizers=normalizers)


# Context length every penalty processor built by ``batch_runner.build_penalty_processors``
# looks at (it passes this as repetition/presence/frequency_context_size).
PENALTY_CONTEXT = 20


def _windowed_penalty(proc) -> bool:
    return bool(getattr(proc, "context_free", False)) or getattr(
        proc, "__module__", ""
    ).startswith("mlx_lm.sample_utils")


def apply_row_processors(processors, logits, context, drafted, calls):
    """Run the request's logits processors over every row of a verify window.

    Row ``j`` is the serial step whose input is the window's ``j``-th token, so it sees the
    committed context (which already ends with the bonus token) plus ``drafted[:j]``;
    stateful token masks count ``calls + j + 1`` generated tokens, as ``j + 1`` serial
    ``process_last_token`` calls would. ``logits`` is ``[1, T, V]``."""
    if len(context) > PENALTY_CONTEXT and all(
        hasattr(p, "pure_at") or hasattr(p, "window_row") or _windowed_penalty(p)
        for p in processors
    ):
        # mlx-lm's penalties read ``tokens[-PENALTY_CONTEXT:]`` and the token mask ignores
        # the tokens, so only the context tail matters: converting a whole 32k-token
        # prompt to an array every verify window was O(context) per round.
        context = context[-PENALTY_CONTEXT:]
    base = mx.array(context, dtype=mx.int32)
    rows = []
    for j in range(logits.shape[1]):
        row = logits[:, j, :]
        history = (
            mx.concatenate([base, mx.array(drafted[:j], dtype=mx.int32)]) if j else base
        )
        for proc in processors:
            if hasattr(proc, "pure_at"):
                row = proc.pure_at(calls + j + 1, row)
            elif hasattr(proc, "window_row"):
                # the tokens a serial run would have fed by this row: the bonus + drafts
                row = proc.window_row([*context[-1:], *drafted[:j]], row)
            else:
                row = proc(history, row)
        rows.append(row)
    return mx.stack(rows, axis=1)


def static_ban(processors) -> frozenset[int]:
    """Ids the request's token masks ban on every step, whatever else they do (``always_banned``)."""
    ids: set[int] = set()
    for p in processors or []:
        fn = getattr(p, "always_banned", None)
        if fn is not None:
            ids.update(fn())
    return frozenset(ids)


class ProcessorWindow:
    """One request's logits processors over a chain of verify windows (shared by the DFlash
    chain and the MTP lane).

    ``history`` is the serial path's token context ending at the window's bonus token. The
    tree verify paths do not use it: their kernels are batch-invariant but not
    serial-arithmetic, and a penalty can turn a low-bit difference of a non-winning logit
    into a different argmax, so a request with processors is verified by the chain under
    ``exact_verify`` (see path_matrix.json, penalties-tree-verify).
    """

    def __init__(self, request, bonus: int):
        self.processors = list(request.processors)
        self.history = list(request.context or []) + [int(bonus)]

    @classmethod
    def for_request(cls, request, bonus: int):
        return (
            cls(request, bonus) if request is not None and request.processors else None
        )

    def apply(self, logits, drafted, emitted: int):
        """``logits`` ``[1, T, V]`` of the window ``[bonus, *drafted]``; ``emitted`` tokens
        have been generated, the first of which came from the prefill."""
        return apply_row_processors(
            self.processors, logits, self.history, drafted, emitted - 1
        )

    def commit(self, tokens) -> None:
        # a serial run feeds the old bonus and every accepted draft (all but the new bonus)
        fed = [self.history[-1], *(int(t) for t in tokens[:-1])]
        self.history.extend(int(t) for t in tokens)
        for proc in self.processors:
            if hasattr(proc, "commit_tokens"):
                proc.commit_tokens(fed)
            elif hasattr(proc, "advance"):
                proc.advance(len(tokens))


def target_rows(logits, masks, emitted, keyed, request=None):
    if masks is not None:
        logits = apply_bitmask(logits, masks)
    from .blocks.head import draw_logits

    if keyed is not None:
        # a sampled draw normalizes in float32 (blocks.head.draw_logits), the report is the same distribution
        probs = normalize_rows(draw_logits(logits))
        target = keyed.sample_positions(
            probs, list(range(emitted, emitted + logits.shape[1]))
        )
    else:
        probs = normalize_rows(logits)  # greedy: the logits' own rounding
        target = mx.argmax(probs, axis=-1)
        if request is not None and request.logprobs and logits.dtype != mx.float32:
            probs = normalize_rows(
                draw_logits(logits)
            )  # float32 only for the reported logprobs
    return target.reshape(1, -1), probs


class SpecRequest:
    """Own first-token logits and bounded accepted-row reports for one request."""

    def __init__(self, logprobs=False, top_logprobs=0):
        self.logprobs = logprobs
        self.top_logprobs = top_logprobs
        self.first_probs = None
        self.pending: deque = deque()
        self.guide = None
        self.processors: list = []  # penalties / bias / token mask, applied per window row
        self.context: list | None = (
            None  # the serial path's token context at the first round
        )
        self.forced_windows = 0
        self.serial_verify_rounds = 0
        self.taken = 0

    def __call__(self, tokens, logits):
        return logits  # the token is drawn from the logits as they are; float32 is for the reported logprobs only

    def record(self, probs, tokens):
        self.pending.extend(self.reports(probs, tokens))

    def reports(self, probs, tokens):
        if not self.logprobs:
            return []
        probs = probs[: len(tokens)]
        ids = mx.array(tokens, mx.int32)
        chosen = mx.take_along_axis(probs, ids[:, None], axis=-1).reshape(-1)
        k = min(self.top_logprobs, probs.shape[-1])
        if k:
            # Match AR ordering, including ties; reduce only committed rows.
            from .blocks.head import top_logprobs_rows

            top_ids, top_vals = top_logprobs_rows(probs, k)
        else:
            top_ids = top_vals = [[] for _ in tokens]
        return [
            (int(tok), float(lp), list(zip(ts, vs, strict=True)))
            for tok, lp, ts, vs in zip(
                tokens, chosen.tolist(), top_ids, top_vals, strict=True
            )
        ]

    def take(self, token):
        self.taken += 1
        if self.first_probs is not None:
            self.record(self.first_probs, [token])
            self.first_probs = None
        tok, lp, top = self.pending.popleft()
        if tok != token:
            raise RuntimeError("speculative logprob row/token mismatch")
        return lp, top
