"""Decode sets of the round driver (M2): the base class of the batches that hold decoding rows.

A decode set owns the ``rows`` of one step (their order is the batch order) and the per-row state the
set keeps between steps. The shared bookkeeping lives here: admitting a row (``_admit``), dropping rows
(``_drop``), the default ``join`` / ``leave`` / ``cut_out`` and the ``arrays`` loop. A family's own
per-row cache function (``_row_arrays``) and its step (``forward``, ``step``) stay in its class.
Nothing here names a model family; the block library (``blocks/``) builds on the same base.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..blocks.speculative import commit_rows


class DecodeSet:
    """Base of the decode sets (``DecodeBatch``, ``FlashNextBatch``, ``GenericBatch``, ``DFlashBatch``)."""

    rows: list
    slots: Any  # the slot buffers of a set that decodes in shared slots (``packed_slot_rows``); see ``_store_layer``
    abort_window: Callable[
        [Any], None
    ]  # per-row window undo, defined by each concrete set
    # True only for the packed Qwen3.5 slot set: its rows decode in shared slot buffers, joining copies the prefill caches into
    # them (the row's own buffers are then free to keep) and a finished row needs ``cut_out`` before its reply is stored
    packed_slot_rows: bool = False

    def _admit(self, row: Any) -> None:
        """Add ``row`` to the decode order; the row's slot is its own id (its caches stay on the row)."""
        row.slot = id(row)
        self.rows.append(row)

    def _drop(self, gone: list) -> None:
        """Remove ``gone`` from the decode order and clear their slots."""
        ids = {id(r) for r in gone}
        for r in gone:
            r.slot = None
        self.rows = [r for r in self.rows if id(r) not in ids]

    def _alloc_slots(self, rows: list) -> None:
        """A slot of ``self.slots`` for each prefilled row, the buffers sized for the longest row plus a window."""
        from .batch import MAX_WINDOW

        need = max(r.n for r in rows) + MAX_WINDOW + 1
        for row in rows:
            row.slot = self.slots.alloc()
        self.slots.reserve(need)

    def _store_layer(self, i: int, rows: list) -> None:
        """Attention layer ``i`` of every joining row into its slot, then the layer is stored and its row cache goes
        before the next layer is written (the join never holds a row's whole cache beside the slot buffers)."""
        for row in rows:
            c = row.cache[i]
            if getattr(c, "k_scales", None) is not None:
                # a restored int8 row cache (a stored reply): its codes are the slot's
                self.slots.write_codes(i, row.slot, c, row.n)
            else:
                self.slots.write_prefix(i, row.slot, c.keys, c.values, row.n)
        self.slots.settle_layer(i)
        for row in rows:
            if isinstance(row.cache, list):
                row.cache[i] = None

    def _row_arrays(self, row: Any) -> list:
        """The arrays one row keeps between steps (the family's own cache function)."""
        raise NotImplementedError

    def join(self, rows: list) -> None:
        """Move prefilled rows into the decode order (rows keep their own caches by default)."""
        for row in rows:
            self._admit(row)

    def leave(self, gone: list) -> None:
        """Drop rows that finished or were cancelled."""
        self._drop(gone)

    def cut_out(self, row: Any) -> None:
        """Give ``row`` its own cache back before it leaves. Rows that keep their own caches have nothing
        to give back; a set that holds rows in shared buffers overrides this."""

    def abort(self) -> None:
        """A failed forward: undo every open window (``abort_window`` per row)."""
        for row in self.rows:
            self.abort_window(row)

    def commit(self, used: list[int]) -> None:
        """Close one round: row ``b`` keeps its first ``used[b]`` window positions (``1 <= used <= len(window)``),
        then the set ends the window. One kept length per row."""
        commit_rows(self, used)

    def end_window(self) -> None:
        """The round's windows are all committed: drop what the layer held for them (default: nothing)."""

    def drop_open(self) -> None:
        """Drop the queued forward the driver never committed (a plain row's pipelined next step whose
        input was the last emitted token and whose rows all leave). Sets that keep their rows' caches
        in place leave the one extra position (a window cache cannot trim); the default keeps it."""

    def arrays(self) -> list:
        """Everything the set keeps between steps (evaluated each step so no lazy graph carries over)."""
        return [a for r in self.rows for a in self._row_arrays(r)]
