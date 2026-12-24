"""A decode step whose GPU work failed ends no running answer (B-534, B-533, B-191).

What is still valid after a failed evaluation cannot be read off the arrays: MLX marks the outputs of a failed command as
evaluated, a K/V append is written in place into the buffer that holds the good rows before it, a copy leaves the only good
buffer behind, and recurrent state has no position to compare. So no device state of a row that took part is kept. What is
certain is on the host: the tokens handed out, the generation index of the next draw, the seeds, and the grammar and
processor states behind the last token handed out.

A row goes on from there: its prompt is prefilled again (from its stored checkpoint, so usually only its end), then its reply
tokens run through the decode forward again, with nothing emitted (``_Row.replay``), in the arithmetic that made them. The
next draw then sees the state it would have seen. Prompts still waiting for their prefill took no part: they keep their
caches if these still evaluate.

Who pays for the memory: when it ran out, or a retry failed again, one row is paused (background work first, then the
newest) and goes on when another row leaves. A row that fails alone twice ends with the error. Every failure without a new
token either pauses a row or ends one, so there is no endless retry.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, cast

import mlx.core as mx

from .. import engagement, fallbacks
from ..memory_admission import MemoryBusyError, metal_oom_refusal
from ..serving.work_scheduler import POLICY
from .contracts import Event, cache_buffers

if TYPE_CHECKING:
    from .driver import RoundDriver, _Row

logger = logging.getLogger(__name__)

# failures without a new token between them after which a row that ran alone ends
ALONE_FAILURES = 2
# a row paused this often, or brought back this often in one reply, ends at the next failure
MAX_PAUSES = 3
MAX_RESTARTS = 16
# how long a paused row waits for another one to leave before it is told to come back later
PAUSED_MAX_S = 600.0


def out_of_memory(exc: BaseException) -> bool:
    return (
        isinstance(exc, MemoryError)
        or str(exc).startswith("[metal::malloc]")
        or metal_oom_refusal(exc) is not None
    )


def device_failure(exc: BaseException) -> bool:
    """The evaluation failed (memory, timeout, hang), not the code that asked for it."""
    return out_of_memory(exc) or str(exc).startswith(("[METAL]", "[metal::"))


class Recovery:
    """The failed-step half of one ``RoundDriver``: which rows are paused, and how a row starts again."""

    def __init__(self, driver: RoundDriver) -> None:
        self.driver = driver
        self.paused: list[_Row] = []
        self.room = False  # a row left since the last pause

    # ── after a failed step ──────────────────────────────────────────────
    def recover(self, exc: Exception, emitted: list[Event]) -> list[Event]:
        """Bring the rows of the failed step back. Returns the events it had already handed out; raises ``exc`` when it is
        no device failure (as before: every row ends)."""
        if not device_failure(exc):
            raise exc
        d = self.driver
        logger.error(
            "a step failed with %d row(s); they go on from their tokens",
            len(d.rows),
            exc_info=True,
        )
        fallbacks.record("decode_step_failed", repr(exc))
        exc.__traceback__ = None  # its frames hold the step's arrays
        over = {id(e.handle) for e in emitted if e.finish or e.fault}
        took_part = {id(r) for r in [*d.batch.rows, *d._pending_join, *d._prefill_rows]}
        rows: list[_Row] = []
        ended: list[_Row] = []
        idle: list[_Row] = []
        for r in {id(r): r for r in [*d.rows, *d.batch.rows]}.values():
            if r.finished or id(r.req.handle) in over:
                ended.append(r)
            elif id(r) in took_part or r.pending is not None or r.cache is None:
                rows.append(r)
            else:
                idle.append(r)
        self._clear([*rows, *ended])
        for r in ended:
            r.finished = False  # nothing of its cache is kept
        d.rows = [r for r in d.rows if r not in ended]
        if ended:
            d._release(ended)
        for r in list(idle):
            try:
                mx.eval(
                    *[a for c in (r.cache, r.mtp_cache) if c for a in cache_buffers(c)]
                )
            except Exception:  # noqa: BLE001 - not intact: it starts again like the others
                idle.remove(r)
                rows.append(r)
                self._forget(r)
        oom = out_of_memory(exc)
        again = any(r.failures for r in rows)
        if d.relief is not None:
            d.relief(oom, again)
        mx.clear_cache()
        for r in rows:
            r.failures += 1
            r.restarts += 1
        # who could give memory: when it ran out, a prompt in the middle of its prefill holds some as well
        holders = [r for r in d.rows if r in rows or (oom and r in idle)]
        for r in list(rows):
            why = self._must_end(r, alone=len(holders) == 1)
            if why:
                logger.error("a request ends after a failed step: %s", why)
                rows.remove(r)
                holders.remove(r)
                d.remove(r.req.handle, failed=True)
                d.failed.append((r.req.handle, exc))
        if len(holders) > 1 and (oom or again):
            victim = self._victim(holders, oom)
            self._pause(victim)
            rows = [r for r in rows if r is not victim]
        for r in rows:
            self._restart(r)
        d._prefilled_last, d._decode_credit = False, 0.0
        engagement.count("failed_step_recovered")
        return emitted

    def _clear(self, rows: list) -> None:
        """Take every row out of the decode set and the drafters, and forget the device state of ``rows``."""
        d = self.driver
        d._open = False
        d.batch.leave(list(d.batch.rows))
        if d.dflash is not None:
            d.dflash.leave(rows)
        if d.head is not None and d.head.rows:
            d.head.leave(list(d.head.rows))
        if d.copy_rows is not None:
            d.copy_rows.drop(rows)
        d._pending_join, d._pending_heads, d._prefill_rows = [], {}, []
        d._prefill_open = None
        for r in rows:
            self._forget(r)
        # storage only, but it may be the slots of the failed step, and the rows need the room
        from ..kernels import buffer_cache

        buffer_cache.release_pool()
        for _ in range(3):
            # commands queued behind the failed one fail here, not in a row that goes on
            try:
                mx.synchronize()
                break
            except Exception:  # noqa: BLE001
                logger.debug("a queued command failed as well", exc_info=True)

    def _forget(self, row: _Row) -> None:
        """Drop all device state of ``row``; its tokens and its host states stay."""
        d = self.driver
        if row.apc is not None:
            row.apc.discard_deferred_checkpoints()
            if row.apc in d._deferred_apcs:
                d._deferred_apcs.remove(row.apc)
        d._lazy_ids.pop(id(row), None)
        row.cache = row.mtp_cache = row.head_cache = row.apc = None
        row.restore_point = row.reference_point = row.adopted_point = None
        row.ahead = row.ahead_extra = row.head_state = row.draft_dev = None
        row.slot = row.hslot = row.snap_ok = row.tm = None
        row.drafts, row.ckpts, row.nd = [], [], 0
        row.n = row.hn = row.hit = row.head_lazy = row.inline_at = 0
        row.broken = row.kv_quantized = row.copy_run = False
        row.memory_wait_until, row.memory_wait_extended = 0.0, False
        row.models_asked_at = 0.0

    def _must_end(self, row: _Row, *, alone: bool) -> str | None:
        if row.speech_tap is not None:
            return "its speech model has read the prompt's rows already"
        if any(
            hasattr(p, "process_last_token") and not hasattr(p, "restart")
            for p in row.req.processors
        ):
            return "one of its logits processors cannot go back"
        if row.restarts > MAX_RESTARTS:
            return f"it was brought back {MAX_RESTARTS} times"
        if row.failures > 1 and row.pauses >= MAX_PAUSES:
            return f"it was paused {MAX_PAUSES} times and still fails"
        if alone and row.failures >= ALONE_FAILURES:
            return "it fails alone"
        return None

    def _victim(self, rows: list, oom: bool) -> _Row:
        """Who waits. Memory: background work first (the one that holds most), then the newest. Any other failure: the row
        that has failed most without a new token."""

        def rank(at: int) -> tuple:
            r = rows[at]
            low = POLICY.is_background(int(getattr(r.req.handle, "priority", 0) or 0))
            return (0 if oom else r.failures, low, len(r.context) if low else 0, at)

        return cast("_Row", rows[max(range(len(rows)), key=rank)])

    def _pause(self, row: _Row) -> None:
        logger.warning(
            "a request is paused after %d tokens until another one ends (%d go on)",
            row.generated,
            len(self.driver.rows) - 1,
        )
        engagement.count("row_paused")
        if self.driver.dflash is not None:
            self.driver.dflash.leave([row])
        self._forget(row)
        row.pauses += 1
        row.paused_at = time.monotonic()
        self.driver.rows.remove(row)
        self.paused.append(row)
        self._waits(row, "paused until another request ends: memory ran out")
        self.room = False

    @staticmethod
    def _waits(row: _Row, why: str | None) -> None:
        """What the request's status says while it is paused."""
        stats = getattr(row.req.handle, "stats", None)
        if stats is not None:
            stats.queue_reason = None if why is None else "memory"
            stats.queue_detail = why

    # ── going on ─────────────────────────────────────────────────────────
    def _restart(self, row: _Row) -> None:
        """Prefill ``row``'s prompt again and queue its reply tokens for the decode forward."""
        d, req = self.driver, row.req
        reply = row.context[len(req.ids) :]
        row.cache = d._new_cache()
        row.mtp_cache = (
            d.head.make_cache() if row.drafting and d.head is not None else None
        )
        row.done, row.pending, row.prompt_scores = 0, None, [None]
        row.replay = list(reply)
        # what a draw took whose token never went out goes back
        row.force, row.force_drawn = [*row.force_drawn, *row.force], []
        if row.miro_was is not None:
            row.miro, row.miro_was = row.miro_was, None
        if row.key is not None:
            row.key = self._key_after(int(req.sampling.seed), row.generated)
        states = {id(p): p for p in [*req.processors, row.penalty] if p is not None}
        for p in states.values():
            if hasattr(p, "restart"):
                p.restart(reply[:-1])
        if row.ngram is not None:
            row.ngram = d._ngram_drafter()
        d.layer.admit(row, req)
        d._restore(row)
        d._plan_inline(row)
        d._ple_admit(row)

    @staticmethod
    def _key_after(seed: int, draws: int) -> mx.array:
        """The stateful sampling key after ``draws`` draws (``RoundDriver._sample`` splits it once for each)."""
        key = mx.random.key(seed)
        for i in range(draws):
            key = mx.random.split(key)[0]
            if i % 64 == 63:
                mx.eval(key)
        return key

    def resume(self) -> None:
        """Before a step: a paused row goes on when another one has left or nothing else runs."""
        d = self.driver
        now = time.monotonic()
        for r in list(self.paused):
            if d.rows and now - r.paused_at > PAUSED_MAX_S:
                self.paused.remove(r)
                room, self.room = self.room, False
                d._release([r])
                self.room = room  # it held nothing
                late = MemoryBusyError(
                    f"memory ran out after {r.generated} tokens and other requests held it for "
                    f"{PAUSED_MAX_S:.0f} s; try again later",
                    5,
                )
                d.failed.append((r.req.handle, late))
        if self.paused and (self.room or not d.rows):
            row = self.paused.pop(0)
            self.room = False
            logger.info("a paused request goes on (%d tokens so far)", row.generated)
            d.rows.append(
                row
            )  # first: if it cannot start, the failed step finds it there
            self._waits(row, None)
            self._restart(row)

    def drop(self, handle: Any) -> list:
        """The paused rows of ``handle``, which wait no longer (cancelled, or everything ends)."""
        gone = [r for r in self.paused if r.req.handle is handle]
        self.paused = [r for r in self.paused if r.req.handle is not handle]
        return gone
