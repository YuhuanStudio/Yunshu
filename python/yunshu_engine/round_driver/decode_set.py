"""Decode sets of the round driver (M2): the base class of the batches that hold decoding rows.

A decode set owns the ``rows`` of one step (their order is the batch order) and the per-row state the
set keeps between steps. The shared bookkeeping lives here: admitting a row (``_admit``), dropping rows
(``_drop``), the default ``join`` / ``leave`` / ``cut_out``, the open windows (``{id(row): handle}``: a family
gives ``_open_window`` / ``_commit_window`` / ``_abort_window``) and the ``arrays`` loop. A family's own
per-row cache function (``_row_arrays``) and its step (``forward``, ``step``) stay in its class.
Nothing here names a model family; the block library (``blocks/``) builds on the same base.
"""

from __future__ import annotations

import logging
from typing import Any, cast

from .. import fallbacks
from ..blocks.speculative import commit_rows

logger = logging.getLogger(__name__)


class DecodeSet:
    """Base of the decode sets (``DecodeBatch``, ``FlashNextBatch``, ``GenericBatch``, ``DFlashBatch``)."""

    rows: list
    slots: Any  # the slot buffers of a set that decodes in shared slots (``packed_slot_rows``); see ``_store_layer``
    # True only for the packed Qwen3.5 slot set: its rows decode in shared slot buffers, joining copies the prefill caches into
    # them (the row's own buffers are then free to keep) and a finished row needs ``cut_out`` before its reply is stored
    packed_slot_rows: bool = False
    # True where the rows' K/V lies in buffers all rows of the set share (``Slots``): a write for one that fails half way
    # may have spoiled those of the others. False: each row has its own caches
    shared_buffers: bool = False
    # the dicts keyed by ``id(row)`` a row takes along when it goes on in another set (``hand_over``)
    ROW_STATE: tuple[str, ...] = ()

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
        self.close_windows(gone)
        self._drop(gone)

    def reset(self) -> None:
        """Every row out and nothing kept, also of rows whose join failed half way (they are not in ``rows`` yet)."""
        self.leave(list(self.rows))

    # -- open windows (blocks/speculative.WindowTransaction) ----------------------------------------------------

    @property
    def windows(self) -> dict[int, Any]:
        """``{id(row): handle}`` of the rows with an open window; the handle is what the family needs to close it."""
        return cast("dict[int, Any]", self.__dict__.setdefault("_windows", {}))

    def hold(self, row: Any, handle: Any) -> None:
        """Record an open window a family's forward created itself (``_open_window`` returned None for it)."""
        self.windows[id(row)] = handle

    def begin_window(self, row: Any, n: int) -> None:
        if id(row) not in self.windows:
            handle = self._open_window(row, n)
            if handle is not None:
                self.hold(row, handle)

    def commit_window(self, row: Any, path: Any) -> None:
        """Keep the first ``len(path)`` positions of the row's window and forget it."""
        self._commit_window(row, self.windows.pop(id(row), None), path)

    def abort_window(self, row: Any) -> None:
        """Undo the row's open window, if it has one; the handle is forgotten even when the undo fails."""
        handle = self.windows.pop(id(row), None)
        if handle is not None:
            self._abort_window(row, handle)

    def close_windows(self, gone: list) -> None:
        """A row that leaves with a window still open (only when an earlier abort failed): abort, then forget."""
        for row in gone:
            if id(row) not in self.windows:
                continue
            try:
                self.abort_window(row)
            except Exception as exc:  # the row is leaving: its release goes on
                logger.warning("window abort of a leaving row failed", exc_info=True)
                fallbacks.record("window_abort_failed", repr(exc))

    def _open_window(self, row: Any, n: int) -> Any:
        """The handle of a window of ``n`` positions about to be forwarded (None: the forward holds it itself)."""
        return None

    def _commit_window(self, row: Any, handle: Any, path: Any) -> None:
        raise NotImplementedError

    def _abort_window(self, row: Any, handle: Any) -> None:
        raise NotImplementedError

    def cut_out(self, row: Any) -> None:
        """Give ``row`` its own cache back before it leaves. Rows that keep their own caches have nothing
        to give back; a set that holds rows in shared buffers overrides this."""

    def hand_over(self, row: Any, to: DecodeSet) -> None:
        """``row`` goes on in ``to``, a set of the same kind over the same model, at the position it is at: with its K/V,
        its recurrent state and what its drafter knows. No forward of it is open."""
        state = {
            name: getattr(self, name).pop(id(row))
            for name in self.ROW_STATE
            if id(row) in getattr(self, name)
        }
        if row.slot is not None:
            self.cut_out(row)
            self.leave([row])
            to.take(row)
        for name, value in state.items():
            getattr(to, name)[id(row)] = value

    def take(self, row: Any) -> None:
        """Admit a row another set has decoded: its caches are as a set of this kind keeps them."""
        self._admit(row)

    def moving_bytes(self, row: Any) -> int:
        """The memory a hand-over of ``row`` needs beside what it holds: none where the row owns its caches."""
        return 0

    def _slot_moving_bytes(self, row: Any) -> int:
        """For a set with shared slots: the copy cut out of them, and the slot it is written to."""
        return 0 if row.slot is None else 2 * int(self.slots.slot_bytes())

    def abort(self) -> None:
        """A failed forward: undo every open window (``abort_window`` per row)."""
        for row in self.rows:
            self.abort_window(row)

    def commit(self, used: list[int]) -> None:
        """Close one round: row ``b`` keeps its first ``used[b]`` window positions (``1 <= used <= len(window)``),
        then the set ends the window. One kept length per row."""
        commit_rows(self, used)

    def end_window(self) -> None:
        """The round's windows are all committed: drop what the layer held for them."""
        self.windows.clear()

    def drop_open(self) -> None:
        """Drop the queued forward the driver never committed (a plain row's pipelined next step whose
        input was the last emitted token and whose rows all leave). Sets that keep their rows' caches
        in place leave the one extra position (a window cache cannot trim); the default keeps it."""
        self.windows.clear()

    def arrays(self) -> list:
        """Everything the set keeps between steps (evaluated each step so no lazy graph carries over)."""
        return [a for r in self.rows for a in self._row_arrays(r)]
