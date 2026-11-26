"""The per-row greedy draft chain of a per-row MTP head, one implementation for every family.

Both native heads (Qwen3.5 ``MTPHead``, Flash-Next ``FlashNextHead``) draft the same way: pick the rows that want
drafts, read the first token out of the head state at each row's last absorbed position (or take the one the absorb
already read), step the head ``depth - 1`` more times feeding it its own token and state, stack the tokens and hand each
row its own ``depth`` of them. The family supplies the readout and one head step; nothing is evaluated here.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import mlx.core as mx


def draft_chain(
    rows: Sequence[Any],
    heads: mx.array,
    depths: Sequence[int],
    first: mx.array | None,
    readout: Callable[[mx.array, list[Any]], mx.array],
    step: Callable[[int, list[Any], mx.array, mx.array], tuple[mx.array, mx.array]],
) -> list[mx.array]:
    """``heads`` [B, ...]: each row's head state at its last absorbed position (``first`` [B] int32: the greedy token
    already read out of it). ``readout(state, live_rows)`` returns greedy ids [live]; ``step(j, live_rows, state, token)``
    runs the head once more for chain position ``j`` and returns the next ``(state, token)``. Returns each row's greedy
    drafts as lazy int32 arrays (rows with depth 0 get an empty array)."""
    empty = mx.zeros((0,), dtype=mx.int32)
    live = [b for b, d in enumerate(depths) if d > 0]
    if not live:
        return [empty for _ in rows]
    sel = mx.array(live, dtype=mx.int32)
    lrows = [rows[b] for b in live]
    hid = heads[sel]
    tok = readout(hid, lrows) if first is None else first[sel]
    steps = [tok]
    for j in range(1, max(depths[b] for b in live)):
        hid, tok = step(j, lrows, hid, tok)
        steps.append(tok)
    table = mx.stack(steps, axis=1)  # [live, deepest]
    out = [empty for _ in rows]
    for i, b in enumerate(live):
        out[b] = table[i, : depths[b]]
    return out
