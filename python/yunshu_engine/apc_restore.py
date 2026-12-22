"""A resumable SSD restore: the padded arrays of a chunked checkpoint built one chunk per scheduler round.

Restoring a long conversation from the SSD tier (450-800K tokens, 10-21 GB) evaluates the padded K/V arrays on the MLX
thread in one block, 2-3 s while the page cache is warm, and every decoding row waits behind it. A ticket does the same
evals (``SpillDiskStore._chunked_arrays_steps``, the code the synchronous restore runs) in units of about one chunk,
and the batch runner gives it one unit per round, so the other rows lose one unit (~25-30 ms) per round instead of the
whole block. When it is done the unchanged lookup takes the finished arrays over (``SpillDiskStore._take_staged``): the
bytes are the ones the synchronous restore would have built, and everything after them (header checks, validator, cache
build, clone, stats) is the lookup's own code.

What a ticket holds until it ends: a pin on every chunk file it will read (``apc_chunks.ChunkRefs.pin``, released at
done / failure / cancel; the checkpoint's own file is leased until the lookup took the arrays over or the ticket closed),
and the padded bytes it reserved, which ``YunshuAPCManager._memory_headroom`` keeps out of other requests' headroom
while they are still being allocated.

Prior art (read 12-19): vLLM's KV connector marks a request waiting for its remote KV and keeps scheduling the others;
SGLang HiCache progresses loads per scheduler step and finishes a failed load as a smaller hit. Here the same: the job
waits in the admission queue, one bounded unit per step, a failure or cancel ends in the normal (synchronous / cold)
path with nothing left behind.
"""

from __future__ import annotations

import logging
import time
from enum import StrEnum
from typing import Any

logger = logging.getLogger(__name__)


class TicketState(StrEnum):
    """A ticket's lifecycle; the values compare equal to their plain strings ("running", ...)."""

    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CLOSED = "closed"


class RestoreTicket:
    def __init__(
        self,
        store,
        path,
        info: dict,
        steps,
        arrays: dict,
        pinned: list[str],
        *,
        tokens: tuple,
        extra_hash: int,
        min_capacity,
    ) -> None:
        self.store = store
        self.path = path
        self.info = info
        self.n = int(info["n"])
        self.tokens = tokens
        self.extra_hash = extra_hash
        self.min_capacity = min_capacity
        self.arrays = arrays
        self.logical: dict | None = None
        self.state = TicketState.RUNNING
        self.reason = ""
        self.holders = 1
        self._steps = steps
        self._pinned = pinned
        self._leased = True
        self._closed = False
        # the budget leaves the checkpoint and its chunks alone until this ticket closes
        self._budget = getattr(store, "budget", None)
        self._held: list = []
        if self._budget is not None:
            from .apc_chunks import chunk_path

            self._held = [path, *(chunk_path(store.dir, c) for c in info["ids"])]
            self._budget.hold(self._held)
        self.reserved = (
            0  # padded bytes the build will allocate (known after the first unit)
        )
        self.allocated = 0  # of them, allocated and zeroed so far
        self._chunk_bytes = 0
        self.n_steps = 0
        self.total_s = 0.0
        self.max_step_s = 0.0
        self.begun = time.perf_counter()

    # -- progress -----------------------------------------------------------------------------------------------

    def step(self, budget_bytes: int | None = None) -> str:
        """Run units until about one chunk's bytes were handled (``budget_bytes``), on the MLX thread; returns the state.

        A unit is one MLX eval of ``_chunked_arrays_steps`` (zero-fill of one padded array, the read of one chunk, its
        copy); zero-fill and copy count their bytes, so a step is about one chunk of work whatever the unit mix.
        Never raises: any failure ends the ticket as TicketState.FAILED with the cause in ``reason`` and everything released."""
        if self.state != TicketState.RUNNING:
            return self.state
        t0 = time.perf_counter()
        spent = 0
        try:
            budget = int(budget_bytes or self._chunk_bytes or 1)
            while spent < budget:
                kind, weight = next(self._steps)
                if kind == "plan":
                    self.reserved = int(weight)
                    self._chunk_bytes = max(
                        1, self.reserved // (len(self.info["ids"]) + 1)
                    )
                    budget = int(budget_bytes or self._chunk_bytes)
                    continue
                if kind == "zero":
                    self.allocated += int(weight)
                spent += int(weight)
        except StopIteration as stop:
            self._finish(stop.value)
        except Exception as exc:
            from .apc_manager import _ChunkMissingError

            what = (
                f"chunk {exc.cid[:12]} missing"
                if isinstance(exc, _ChunkMissingError)
                else f"{type(exc).__name__}: {exc}"
            )
            self._fail(what, exc_info=not isinstance(exc, _ChunkMissingError))
        finally:
            dt = time.perf_counter() - t0
            self.n_steps += 1
            self.total_s += dt
            self.max_step_s = max(self.max_step_s, dt)
        return self.state

    def _finish(self, logical) -> None:
        if logical is None:
            self._fail("chunks do not match the checkpoint")
            return
        self.logical = logical
        self._release_pins()
        self.state = TicketState.DONE
        self._steps = None
        self.store._stage(self)
        from . import engagement

        engagement.count("apc_restore_ticket_done")
        logger.info(
            "APC restore ticket done: %d tokens, %d step(s), %.0f ms of steps (longest %.0f ms), %.1f ms per step, %.2f s since begin",
            self.n,
            self.n_steps,
            self.total_s * 1000,
            self.max_step_s * 1000,
            self.total_s * 1000 / max(1, self.n_steps),
            time.perf_counter() - self.begun,
        )

    def _fail(self, reason: str, exc_info: bool = False) -> None:
        self.reason = reason
        logger.warning(
            "APC restore ticket failed (%s) after %d step(s); the lookup restores or goes cold on its own",
            reason,
            self.n_steps,
            exc_info=exc_info,
        )
        from . import fallbacks

        fallbacks.record("apc_restore_step_failed", reason)
        self.close(TicketState.FAILED)

    # -- ownership ------------------------------------------------------------------------------------------------

    def _release_pins(self) -> None:
        pinned, self._pinned = self._pinned, []
        if pinned:
            self.store._unpin_chunks(pinned)

    def release(self) -> None:
        """One holder (a job) lets go; the last one closes a ticket nobody consumed."""
        self.holders -= 1
        if self.holders <= 0:
            self.close()

    def close(self, state: TicketState = TicketState.CLOSED) -> None:
        """End the ticket: staged arrays dropped (unevaluated or evaluated, they free with their last reference), pins and the
        file lease released. Idempotent; safe at any step boundary (cancel)."""
        if self._closed:
            return
        self._closed = True
        if self.state != TicketState.FAILED:
            self.state = state
        self._steps = None
        self.arrays = {}
        self.logical = None
        self._release_pins()
        if self._held and self._budget is not None:
            self._budget.unhold(self._held)
            self._held = []
        if self._leased:
            self._leased = False
            self.store._release(self.path)
        self.store._unstage(self)

    @property
    def done(self) -> bool:
        return self.state == TicketState.DONE

    @property
    def ended(self) -> bool:
        return self.state != TicketState.RUNNING

    def unallocated(self) -> int:
        """Bytes the build will still allocate: kept out of other requests' memory headroom."""
        return (
            max(0, self.reserved - self.allocated)
            if self.state == TicketState.RUNNING
            else 0
        )

    def covers(self, token_ids: Any, extra_hash: int) -> bool:
        n = self.n
        return (
            extra_hash == self.extra_hash
            and len(token_ids) > n
            and tuple(map(int, token_ids[:n])) == self.tokens
        )
