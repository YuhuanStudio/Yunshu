"""Speculative decode, structural block: the draft -> verify -> accept contract every layer plugs into.

A layer supplies one thing, the window forward (``forward(lens, tokens) -> logits`` whose arithmetic equals
one-token decode, so spec on == spec off). Everything else is shared and lives here or in the driver step that
calls it: a ``Drafter`` proposes, the driver feeds ``[pending, *draft]`` as one window, ``accepted_length``
decides how much of it the target keeps, the drafter is told what landed, and the layer's cache transaction
(``DecodeSet.commit(used)``) keeps exactly the kept positions.

Pure Python, no MLX. ``Proposal.parents`` is None for a chain; a tree stack (DFlash copy drafts) supplies the
parent index of every node and accepts a path instead of a prefix, so the contract does not hard-code chains.
"""

from __future__ import annotations

from collections.abc import Container, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

LAST_HIDDEN = (
    -1
)  # ``Drafter.taps`` entry: the target's final hidden state rather than a layer index

# The packed verify's row limit. The lane's fast tree widened to 64 rows (copy rounds,
# tree_verify.FAST_MAX_ROWS) with a one-row bit-equality probe; the driver's multi-row packs were
# validated at 32 and keep it until the same probe runs on a packed window.
DRIVER_MAX_ROWS = 32


@dataclass(frozen=True)
class Proposal:
    """Draft tokens after the pending token: a chain (``parents`` None) or a tree (parent index per node,
    -1 for a child of the pending token)."""

    tokens: tuple[int, ...]
    parents: tuple[int, ...] | None = None

    def __len__(self) -> int:
        return len(self.tokens)


@runtime_checkable
class Drafter(Protocol):
    """One row's draft source (n-gram, draft LM, Gemma assistant, DSpark, DFlash row, MTP head).

    Declarations the driver reads: ``mode`` (the engaged-mode label the verify harness matches), ``taps`` (target
    layers whose hiddens it reads, ``LAST_HIDDEN`` for the final one), ``window`` (prompt positions of context it
    keeps), ``needs_hidden`` / ``needs_target_cache`` and ``lone_only`` (False: per-row state, any batch).
    Rejected positions never enter a drafter's state, so a drafter needs no rollback of its own."""

    mode: str
    needs_hidden: bool
    needs_target_cache: bool
    lone_only: bool
    taps: tuple[int, ...]
    window: int

    def propose(self, context: list[int], room: int) -> list[int]:
        """Up to ``room`` draft tokens after ``context[-1]``; empty means a plain step."""
        ...

    def observe(self, drafted: int, landed: int) -> None:
        """One window: ``drafted`` tokens proposed, ``landed`` accepted."""
        ...

    def observe_step(self, length: int, seconds: float) -> None:
        """One decode step of window ``length`` took ``seconds`` (the per-length window cost behind
        ``allocate.window_depth``)."""
        ...

    def absorb(self, hidden: Any) -> None:
        """Committed positions' tap hiddens (prompt tail first, then each step's kept positions)."""
        ...


@runtime_checkable
class HiddenDrafter(Drafter, Protocol):
    """A drafter with ``needs_hidden``: the driver hands it the target's hidden state at the last kept position."""

    def carry(self, hidden: Any) -> None: ...


def accepted_length(
    window: Sequence[int], target: Sequence[int], stops: Container[int] = ()
) -> int:
    """Greedy chain verification: how many tokens of ``window`` (``[pending, *draft]``) the target keeps.

    ``target[j]`` is the target's own token after ``window[j]``. The pending token is always kept; draft ``j`` is
    kept while it equals what the target produced after the position before it. Returns ``keep`` in
    ``1 .. len(window)``; the emitted tokens are ``target[:keep]`` (the last one is the bonus token).

    ``stops`` are the token ids that end the row (the driver's stop set): the walk never accepts past a
    target token in ``stops`` — a round that ends the request counts only up to the stop token, so the
    landed stats never include positions the commit trim already cut (upstream mlx-serve 8969ad8f1's
    walkTree EOS guard; the emitted tokens are identical either way, ``_emit`` stops at the same token)."""
    keep = 1
    while keep < len(window):
        want = target[keep - 1]
        if want in stops:
            break
        if window[keep] != want:
            break
        keep += 1
    return keep


def accepted_path(
    window: Sequence[int],
    parents: Sequence[int],
    target: Sequence[int],
    stops: Container[int] = (),
) -> list[int]:
    """Greedy tree verification: rows of the accepted path (root first). Follow the child whose token is the
    target's own token after the current row. A chain (``parents[i] == i - 1``) gives ``range(accepted_length)``.
    ``stops``: as in ``accepted_length`` — the walk returns before a row whose target token ends the row."""
    children: dict[int, list[int]] = {}
    for row in range(1, len(window)):
        children.setdefault(parents[row], []).append(row)
    path = [0]
    while True:
        want = target[path[-1]]
        if want in stops:
            return path
        nxt = next((c for c in children.get(path[-1], ()) if window[c] == want), None)
        if nxt is None:
            return path
        path.append(nxt)


@dataclass(frozen=True)
class Accepted:
    """The outcome of one verified window: ``path`` rows of the window kept (root first) and the ``tokens``
    they commit (the drafts on the path, then the target's bonus token after the last one)."""

    path: tuple[int, ...]
    tokens: tuple[int, ...]


def accept(
    pending: int,
    proposal: Proposal,
    target: Sequence[int],
    stops: Container[int] = (),
) -> Accepted:
    """Verify one row's window ``[pending, *proposal.tokens]`` against ``target`` (the target's token after
    every window row). ``target`` is what the row's sampler drew: the argmax for a greedy row, the keyed
    sample for a sampled row, so the same rule serves both (a sampled row's draft must equal the keyed draw).
    A chain proposal accepts a prefix, a tree proposal a path. ``stops``: as in ``accepted_length`` — serving
    callers pass the row's stop-token set so a round that ends the request never counts positions past it."""
    window = [pending, *proposal.tokens]
    if proposal.parents is None:
        path = list(range(accepted_length(window, target, stops)))
    else:
        # ``parents`` index nodes of the draft; window row i + 1 is node i, row 0 the pending token
        path = accepted_path(
            window, [-1, *(p + 1 for p in proposal.parents)], target, stops
        )
    tokens = [window[r] for r in path[1:]] + [int(target[path[-1]])]
    return Accepted(tuple(path), tuple(tokens))


def window_spans(widths: Sequence[int]) -> list[tuple[int, int]]:
    """``(start, end)`` of every row's window inside the rows' windows laid back to back."""
    spans, at = [], 0
    for w in widths:
        spans.append((at, at + int(w)))
        at += int(w)
    return spans


def check_rows(tokens: Sequence[Any], caches: Sequence[Any], who: str) -> None:
    """The rows of one packed verify: one window per cache, no cache shared between rows."""
    if not tokens or len(tokens) != len(caches):
        raise ValueError(f"{who} needs matching nonempty tokens and caches")
    if len({id(c) for c in caches}) != len(caches):
        raise ValueError(f"{who} needs independent caches")


def commit_rows(batch: Any, used: Sequence[int]) -> None:
    """Close one round: every row of ``batch`` keeps its first ``used[b]`` window positions (``commit_window``
    per row), then the batch ends the window (``end_window``)."""
    for row, u in zip(batch.rows, used, strict=True):
        batch.commit_window(row, range(int(u)))
    batch.end_window()


@runtime_checkable
class WindowTransaction(Protocol):
    """The cache contract of one verified window, owned by the layer's cache classes (not by a stack):
    ``begin_window`` opens it before the window forward (``n`` positions appended), ``commit_window`` keeps the accepted
    ``path`` rows (a chain keeps a prefix, a tree gathers the path's nodes), ``abort_window`` undoes the open window
    of a row when a forward fails. GenericBatch (`start_speculative_cache` or ``trim``), the packed ``DecodeBatch`` /
    ``DFlashBatch`` slot buffers and the Flash-Next row caches implement it today under their own names."""

    def begin_window(self, row: Any, n: int) -> None: ...

    def commit_window(self, row: Any, path: Sequence[int]) -> None: ...

    def abort_window(self, row: Any) -> None: ...

    def end_window(self) -> None: ...
