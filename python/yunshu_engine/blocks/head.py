"""Top-k log-probabilities without a full-vocab sort.

``top_logprobs_device`` is the one selection: each element becomes a unique uint64 key (value order, then token id), one
``argpartition`` and a k-wide sort give the exact order with no tie or NaN case to detect, lazily and without a host sync.
``top_logprobs_rows`` is its host view (one ``tolist`` per array).

Order contract (the stable argsort of the text path): descending log-prob, equal values by ascending token id, NaN above everything.
"""

from __future__ import annotations

from typing import cast

import mlx.core as mx


def top_logprobs_rows(
    log_probs: mx.array, k: int
) -> tuple[list[list[int]], list[list[float]]]:
    """Top-k ids/values per row of ``[N, V]`` ``log_probs`` as host lists: the exact selection of
    :func:`top_logprobs_device` (descending value, equal values by ASCENDING token id, NaN above everything)
    with one ``tolist`` per array. One algorithm: the batched ``argpartition`` plus tie-repair this used to
    run is gone (every row it could not settle was redone by the device selection anyway)."""
    n, vocab = log_probs.shape
    k = max(0, min(int(k), vocab))
    if k == 0 or n == 0:
        return [[] for _ in range(n)], [[] for _ in range(n)]
    ids, vals = top_logprobs_device(log_probs, k)
    mx.eval(ids, vals)
    return cast(list[list[int]], ids.tolist()), cast(list[list[float]], vals.tolist())


def draw_logits(x: mx.array) -> mx.array:
    """The logits a SAMPLED draw normalizes: float32, whatever the model's dtype and whichever path (plain step, verify window,
    DFlash tree, constrained lane) draws. A log-softmax over a 150K+ vocabulary in bf16 is a lossy sampling distribution; one
    rule for every layer and draft mode keeps spec on == spec off for sampled rows. A greedy draw keeps the logits' own
    rounding (serial greedy decoding's tie rule), so it never goes through here."""
    return x.astype(mx.float32)


def row_logprobs(x: mx.array, *, normalizers: list[mx.array] | None = None) -> mx.array:
    """Log-probabilities of the rows of ``x`` [n, V], each through its own ``[1, V]`` reduction.

    A verify window of n rows and n plain steps must report the same bits: the sum inside ``logsumexp`` is one fixed
    reduction per row only when it is called on one row, so a window's rows are never reduced as one ``[n, V]`` block.
    The one rule behind the round driver's reports and ``constrained_spec.normalize_rows``."""
    n = int(x.shape[0])
    norms = [mx.logsumexp(x[j : j + 1], axis=-1, keepdims=True) for j in range(n)]
    if normalizers is not None:
        normalizers.append(norms[0] if n == 1 else mx.concatenate(norms, axis=0))
    if n == 1:
        return x - norms[0]
    return mx.concatenate([x[j : j + 1] - norms[j] for j in range(n)], axis=0)


def _orderable_u32(x: mx.array) -> mx.array:
    """float32 -> uint32 whose unsigned order is the sort order ``mx.argsort`` gives:
    -inf < finite < +inf < NaN (every NaN equal), -0.0 == +0.0."""
    bits = (x + 0.0).view(mx.uint32)  # +0.0 folds -0.0 into +0.0
    key = mx.where((bits >> 31) == 1, ~bits, bits | mx.array(0x80000000, mx.uint32))
    return mx.where(mx.isnan(x), mx.array(0xFFFFFFFF, mx.uint32), key)


def top_logprobs_device(log_probs: mx.array, k: int) -> tuple[mx.array, mx.array]:
    """Top-k ``(ids int32 [N, k], values [N, k])`` of ``[N, V]`` ``log_probs``, lazily.

    Order: descending value, equal values by ASCENDING token id (the text path's order;
    mlx-vlm's own ``GenerationBatch`` sort breaks ties by descending id, the values are the
    same bit for bit); NaN ranks above everything, -inf tails and ties included. No
    full-vocab sort and no host sync. Each element becomes one uint64 key
    ``order(value) << 32 | (0xFFFFFFFF - token_id)``; the keys are unique, so a single ``argpartition``
    selects exactly the right k and a k-wide sort orders them -- no ambiguity to detect.
    Rows are independent, so a batched row equals the same row alone. Nothing is
    evaluated here: the caller keeps the double-buffered decode pipelining.
    """
    n, vocab = log_probs.shape
    k = max(1, min(int(k), vocab))
    key = (_orderable_u32(log_probs.astype(mx.float32)).astype(mx.uint64) << 32) | (
        mx.array(0xFFFFFFFF, mx.uint64) - mx.arange(vocab, dtype=mx.uint64)
    )[None]
    inv = ~key  # smallest inverted key == largest key
    part = mx.argpartition(inv, k - 1, axis=-1)[:, :k]
    order = mx.argsort(mx.take_along_axis(inv, part, axis=-1), axis=-1)
    idx = mx.take_along_axis(part, order, axis=-1).astype(mx.int32)
    return idx, mx.take_along_axis(log_probs, idx, axis=-1)


def device_topk_supported() -> bool:
    """The uint64 argpartition/shift path works on the current MLX device."""
    try:
        i, v = top_logprobs_device(mx.array([[0.0, 1.0, 1.0, float("nan")]]), 2)
        mx.eval(i, v)
        return i.tolist() == [[3, 1]]
    except Exception:  # noqa: BLE001
        return False
