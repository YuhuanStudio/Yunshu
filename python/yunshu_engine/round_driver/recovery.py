"""A decode step whose GPU work failed ends no running answer (B-534, B-533, B-191).

What is still valid after a failed evaluation cannot be read off the arrays: MLX marks the outputs of a failed command as
evaluated, a K/V append is written in place into the buffer that holds the good rows before it, a copy leaves the only good
buffer behind, and recurrent state has no position to compare. So no device state of a row that took part is kept. What is
certain is on the host: the tokens handed out, the generation index of the next draw, the seeds, and the grammar and
processor states behind the last token handed out.

A row goes on from there: its prompt is prefilled again (from its stored checkpoint, so usually only its end), then its reply
tokens run through the decode forward again, with nothing emitted (``_Row.replay``). Where the prefill is split-invariant the
next draw then sees the state it would have seen. Where it is not (Qwen4, and layouts without the split kernels) the prompt
positions from the restored checkpoint on are computed in other pieces than the first time: the same quality, not the same
bits (B-602 on Qwen4-35B: K/V before the checkpoint identical, from it on different; only a near tie changes a token).
Prompts still waiting for their prefill took no part: they keep their
caches if these still evaluate.

Who pays for the memory: when it ran out, or a retry failed again, one row is paused (background work first, that of another
driver too, then the newest). For every row that leaves one paused row goes on, the next when that one has sent a token.
A row that fails alone twice ends with the error. Every failure without a new token either pauses a row or ends one, so there
is no endless retry. A failure in the recovery itself is the next failed step.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, cast

import mlx.core as mx

from .. import engagement, fallbacks
from ..memory_admission import (
    MemoryBusyError,
    command_failed,
    device_failure,
    out_of_memory,
)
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
# a paused row for which nobody left tries again after this long, four times as long after each further pause
RETRY_S = 2.0


class Recovery:
    """The failed-step half of one ``RoundDriver``: which rows are paused, and how a row starts again."""

    def __init__(self, driver: RoundDriver) -> None:
        self.driver = driver
        self.paused: list[_Row] = []
        self.room = (
            0  # rows that left since the last pause and whose place nobody has taken
        )
        self.trying: _Row | None = None  # it went on last and has not sent a token yet
        self.unsettled: list[_Row] = []  # rows whose restart is not complete
        self.inside = False  # a step runs
        self.late: Exception | None = None  # see ``saw``
        self.heard: Exception | None = None  # the late failure is another driver's
        self.told: Exception | None = None  # the others know of the late failure
        self.beside: Exception | None = None  # it was in work beside the step

    # ── after a failed step ──────────────────────────────────────────────
    def saw(self, exc: Exception) -> None:
        """A device failure in work the rows can do without (a copy for the cache). A failed command may have taken the rows'
        own queued work with it: the step has failed, at once, for its next token may be read from that work. Between two
        steps the next one fails (``raise_late``)."""
        if not command_failed(exc):
            return
        if self.inside:
            self.beside = exc
            raise exc
        exc.__traceback__ = None  # its frames hold the cache that was to be stored
        self._tell(exc)
        if self.driver.rows:
            self.late = self.told = self.beside = exc

    def hear(self, exc: Exception) -> None:
        """Another driver's command failed; the rows here may have work queued on the same stream."""
        if self.driver.rows:
            self.late = self.heard = exc

    def _tell(self, exc: Exception) -> None:
        """The other drivers of the model have their work on the same stream."""
        for other in self.driver.others() if self.driver.others is not None else ():
            if other is not self.driver:
                other.recovery.hear(exc)

    def forget_late(self) -> None:
        """With its last row a noted failure is gone too: it is not the next request's."""
        if self.late is not None and not self.driver.rows:
            logger.warning("a noted failure has no row left: %r", self.late)
            self.late = self.heard = self.told = self.beside = None

    def raise_late(self) -> None:
        exc, self.late = self.late, None
        if exc is not None and self.driver.rows:
            raise exc

    def recover(self, exc: Exception, emitted: list[Event]) -> list[Event]:
        """Bring the rows of the failed step back. Returns the events it had already handed out; raises ``exc`` when it is
        no device failure (as before: every row ends)."""
        for _ in range(MAX_RESTARTS + 2):  # each pass counts as a restart of its rows
            if not device_failure(exc):
                break
            mine = exc is not self.heard
            told, beside = exc is self.told, exc is self.beside
            self.late = self.heard = self.told = self.beside = None
            if mine and not told and command_failed(exc):
                self._tell(exc)
            try:
                self._recover(exc, emitted, mine, beside)
                return emitted
            except Exception as again:  # noqa: BLE001 - raised again unless it is the next device failure
                exc = again
        raise exc

    def _recover(
        self, exc: Exception, emitted: list[Event], mine: bool, beside: bool
    ) -> None:
        """``mine``: this driver's failure, not one it was told of. ``beside``: in a copy for a cache, which is no try of a
        row; after a few restarts a row makes none (``_restart``)."""
        d = self.driver
        logger.error(
            "a step failed with %d row(s); they go on from their tokens",
            len(d.rows),
            exc_info=True,
        )
        fallbacks.record("decode_step_failed", repr(exc))
        exc.__traceback__ = None  # its frames hold the step's arrays
        over = {id(e.handle) for e in emitted if e.finish or e.fault}
        took_part = {
            id(r)
            for r in [
                *d.batch.rows,
                *d._pending_join,
                *d._prefill_rows,
                *self.unsettled,
            ]
        }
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
        self.unsettled = rows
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
        # another driver's failure: these rows only go back, that driver sees to the memory
        oom = mine and out_of_memory(exc)
        again = mine and any(r.failures for r in rows)
        # background work of another driver may make room; background work itself waits for the others
        gave = d.relief is not None and bool(d.relief(oom, again))
        waits = oom and d.yields_to is not None and bool(d.yields_to())
        mx.clear_cache()
        for r in rows:
            r.failures += mine and not beside
            r.restarts += mine
            r.copy_restarts += beside
        # who could give memory: when it ran out, a prompt in the middle of its prefill holds some as well
        holders = [r for r in d.rows if r in rows or (oom and r in idle)]
        for r in list(rows):
            why = self._must_end(
                r,
                alone=len(holders) == 1 and not (waits or beside),
                given=gave or not mine,
            )
            if why:
                logger.error("a request ends after a failed step: %s", why)
                rows.remove(r)
                holders.remove(r)
                d.remove(r.req.handle, failed=True)
                d.failed.append((r.req.handle, exc))
        if holders and not gave and (len(holders) > 1 or waits) and (oom or again):
            victim = self._victim(holders, oom)
            self._pause(victim, "memory ran out")
            rows = [r for r in rows if r is not victim]
        self.unsettled = list(rows)
        for r in rows:
            self._restart(r)
        self.unsettled = []
        d._prefilled_last, d._decode_credit = False, 0.0
        if d.busy():
            engagement.count("failed_step_recovered")

    def _clear(self, rows: list) -> None:
        """Take every row out of the decode set and the drafters, and forget the device state of ``rows``."""
        d = self.driver
        d._open = False
        d._empty_set()
        if d.dflash is not None:
            d.dflash.leave(rows)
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
        d._pending_heads.pop(id(row), None)
        row.cache = row.mtp_cache = row.head_cache = row.apc = None
        row.restore_point = row.reference_point = row.adopted_point = None
        row.ahead = row.ahead_extra = row.head_state = row.draft_dev = None
        row.slot = row.hslot = row.snap_ok = row.tm = None
        row.drafts, row.ckpts, row.nd = [], [], 0
        row.n = row.hn = row.hit = row.head_lazy = row.inline_at = 0
        row.broken = row.kv_quantized = row.copy_run = False
        row.memory_wait_until, row.memory_wait_extended = 0.0, False
        row.models_asked_at = 0.0

    @staticmethod
    def _cannot_restart(row: _Row) -> str | None:
        if row.speech_tap is not None:
            return "its speech model has read the prompt's rows already"
        if any(
            hasattr(p, "process_last_token") and not hasattr(p, "restart")
            for p in row.req.processors
        ):
            return "one of its logits processors cannot go back"
        return None

    def _must_end(self, row: _Row, *, alone: bool, given: bool) -> str | None:
        """Why ``row`` cannot go on, or None. ``given``: something else made room, so no count of its tries ends it."""
        if (why := self._cannot_restart(row)) is not None:
            return why
        if given:
            return None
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

    def hold(self, row: _Row, why: str) -> None:
        """A row that already answers reads its prompt again and the next part does not fit: it waits instead of ending."""
        d = self.driver
        if row.apc is not None and row.apc in d._deferred_apcs:
            d._flush_pending([row.apc])  # it goes on from as far as it got
        self._pause(row, why)

    def give_way(self, handle: Any = None) -> bool:
        """Between two steps: pause one row (that of ``handle``), for a request of another driver that goes first. False:
        there is none that could start again."""
        d = self.driver
        rows = [
            r
            for r in d.rows
            if not r.finished
            and (handle is None or r.req.handle is handle)
            and self._cannot_restart(r) is None
        ]
        if not rows:
            return False
        row = self._victim(rows, True)
        d._drop_ahead([row])
        d._pending_join = [r for r in d._pending_join if r is not row]
        d.batch.leave([row])
        if d.head is not None and row.hslot is not None:
            d.head.leave([row])
        if d.copy_rows is not None:
            d.copy_rows.drop([row])
        self._pause(row, "a request that goes first needs its memory", failed=False)
        return True

    def take_in(self, row: _Row) -> bool:
        """``row`` lost its device state on the way here from another driver: it starts again in the place it has left. False:
        it cannot be read again."""
        self._forget(row)
        if (why := self._cannot_restart(row)) is not None:
            logger.error("a request ends after a failed move: %s", why)
            return False
        row.paused, row.paused_at = True, time.monotonic()
        row.waiting_since = row.waiting_since or row.paused_at
        self.paused.append(row)
        self.room += 1
        self._waits(row, "starts again: it could not be moved")
        return True

    def _pause(self, row: _Row, why: str, *, failed: bool = True) -> None:
        """``failed``: a step did; such a pause counts against the row (``_must_end``)."""
        logger.warning(
            "a request is paused after %d tokens, %d go on: %s",
            row.generated,
            len(self.driver.rows) - 1,
            why,
        )
        engagement.count("row_paused")
        if self.driver.dflash is not None:
            self.driver.dflash.leave([row])
        self._forget(row)
        row.pauses += failed
        row.paused_at = time.monotonic()
        row.waiting_since = row.waiting_since or row.paused_at
        row.paused = True
        self.driver.rows.remove(row)
        self.paused.append(row)
        self._waits(row, f"paused until there is memory again: {why}")
        self.room = 0
        if self.trying is row:
            self.trying = None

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
            # a forced token draws nothing: the draws behind the tokens that are out, not the tokens
            row.key_draws = row.key_sent
            row.key = self._key_after(int(req.sampling.seed), row.key_sent)
        states = {id(p): p for p in [*req.processors, row.penalty] if p is not None}
        for p in states.values():
            if hasattr(p, "restart"):
                p.restart(reply[:-1])
        if row.ngram is not None:
            row.ngram = d._ngram_drafter()
        d.layer.admit(row, req)
        if row.copy_restarts <= MAX_PAUSES:
            d._restore(row)
        else:
            # it is the copy for the cache that fails each time: read from the start, cut the same, store nothing
            d._plan_only(row)
        if row.hit and row.apc is not None:
            row.apc.manager.retract_lookup(row.hit, served=True)  # counted at its start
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

    def _may_go(self, row: _Row, now: float) -> bool:
        d = self.driver
        if self.trying is not None or (d.yields_to is not None and d.yields_to()):
            return False
        if self.room:
            return True
        # nobody left: it tries by itself, alone or when the host says that it fits
        if now - row.paused_at < RETRY_S * 4 ** (row.pauses - 1):
            return False
        return not d.rows or (d.room_for is not None and bool(d.room_for(row)))

    def sent(self, row: _Row) -> None:
        """``row`` has sent a new token."""
        row.failures, row.waiting_since = 0, 0.0
        if self.trying is row:
            self.trying = None

    def resume(self) -> None:
        """Before a step: one paused row goes on, if there is room (``_may_go``)."""
        if not self.paused:
            return
        d = self.driver
        now = time.monotonic()
        if self.trying is not None and self.trying not in d.rows:
            self.trying = None
        for row in list(self.paused):
            if self._may_go(row, now):
                self.paused.remove(row)
                self.room = max(0, self.room - 1)
                self.trying, row.paused = row, False
                logger.info(
                    "a paused request goes on (%d tokens so far)", row.generated
                )
                # first: if it cannot start, the failed step finds it there
                d.rows.append(row)
                self.unsettled = [row]
                self._waits(row, None)
                self._restart(row)
                self.unsettled = []
            elif d.yields_to is None and now - row.waiting_since > PAUSED_MAX_S:
                # (work that waits for others does so without a limit)
                self.paused.remove(row)
                d._release([row])
                late = MemoryBusyError(
                    f"memory ran out after {row.generated} tokens and did not come back for "
                    f"{PAUSED_MAX_S:.0f} s; try again later",
                    5,
                )
                d.failed.append((row.req.handle, late))
        if not d.rows and self.paused and (d.yields_to is None or not d.yields_to()):
            time.sleep(0.02)  # nothing runs until one of them may try: do not spin

    def move(self, handle: Any, to: Recovery) -> bool:
        """Hand the paused row of ``handle`` to another driver of the same model, which waits for its place from now on. A
        paused row has no device state. False: it is not paused here."""
        rows = [r for r in self.paused if r.req.handle is handle]
        self.paused = [r for r in self.paused if r.req.handle is not handle]
        for r in rows:
            # it waited for others until now, not for memory
            r.waiting_since = time.monotonic()
        to.paused += rows
        return bool(rows)

    def drop(self, handle: Any) -> list:
        """The paused rows of ``handle``, which wait no longer (cancelled, or everything ends)."""
        gone = [r for r in self.paused if r.req.handle is handle]
        self.paused = [r for r in self.paused if r.req.handle is not handle]
        return gone
