"""Host-side stage timers of one cold request (perf_counter only: no added eval or sync).

One INFO line per request when its first token is ready, the same format on the round driver and on
the older speculative lane::

    fn_ttft path=<driver|lane> ids=N hit=H segs=K | submit=a stand=b wait=c ckpt=d capture=e head=f draw=g
        emit=h tail=i (submit: kv= ple= pre= replay= snap= rest=) other=j total=t ms

The stages tile the span from the first prefill atom to the end-of-step eval, so ``other`` is what no
stage claims. ``stand`` is not work: it is the turns of OTHER rows this row's own prefill steps waited
between (the round driver interleaves rows on one Metal thread), which is why it is a stage and not
part of ``submit``.

``submit`` is NOT only host-side graph building. Its parts say where its time went:

============ ==========================================================
``kv``       ``reserve_prompt_kv`` — the prompt's K/V space reserved
``ple``      the PLE table prefetch (Flash-Next reads its rows from SSD:
             the wait for them is charged here, not to ``wait``)
``pre``      one ``layer.prefill`` per prompt segment. On the packed and
             Flash-Next layers this queues the family's own prefill graph;
             on the generic layer it is the model's own upstream forward
``replay``   the tail-checkpoint replay lookup and restore (in-place resume)
``snap``     the snapshot taps of the checkpoints inside the step
``rest``     the rest of the span (preempt event, concatenation, lookahead)
============ ==========================================================

``wait`` is the eval that returns (where the queued GPU time of ``pre`` shows), ``ckpt`` APC
checkpoint stores, ``capture`` the drafter's feature absorb, ``head`` the MTP head's prompt prefill
graph, ``draw`` the first-token sampling graph, ``emit`` event creation, ``tail`` the end-of-step eval
of the remaining caches.
"""

from __future__ import annotations

import logging
import time

logger = logging.getLogger("yunshu_engine.fn_ttft")

STAGES = (
    # ``submit`` is not here: it is the sum of SUBMIT_PARTS (``Timer.submit_s``), printed first
    "stand",  # turns of other rows between this row's own prefill steps
    "wait",
    "ckpt",
    "capture",
    "head",
    "draw",
    "emit",
    "tail",
)
# what ``submit`` is made of: it is their sum, printed before the stages and again in brackets, so
# the line keeps its old shape and a reader can see where the time went. They tile it exactly.
SUBMIT_PARTS = ("kv", "ple", "pre", "replay", "snap", "rest")


class Timer:
    """Accumulates stage seconds; ``mark(stage)`` charges the time since the previous mark."""

    def __init__(self) -> None:
        self.t0 = self.last = time.perf_counter()
        self.stage: dict[str, float] = dict.fromkeys(STAGES, 0.0)
        self.part: dict[str, float] = dict.fromkeys(SUBMIT_PARTS, 0.0)
        self.segs = 0

    def mark(self, stage: str) -> None:
        now = time.perf_counter()
        self.stage[stage] += now - self.last
        self.last = now

    def mark_part(self, name: str) -> None:
        """Charge the time since the previous mark to one part of ``submit``."""
        now = time.perf_counter()
        self.part[name] += now - self.last
        self.last = now

    def note_gap(self, began: float) -> float:
        """Charge the time between the previous mark and ``began`` (the next step's start) to
        ``stand`` and return it: the turns of other rows this row waited for. Only a row timer that
        spans more than one prefill step can see the gap, so the driver hands it the next step's t0."""
        gap = began - self.last
        if gap > 0.0:
            self.stage["stand"] += gap
            return gap
        return 0.0

    @property
    def submit_s(self) -> float:
        """The whole submit span: its parts tile it, so no separate mark charges it."""
        return sum(self.part.values())

    def merge(self, other: Timer) -> None:
        for k, v in other.stage.items():
            self.stage[k] += v
        for k, v in other.part.items():
            self.part[k] += v
        self.segs += other.segs
        self.t0 = min(self.t0, other.t0)
        self.last = max(self.last, other.last)

    def line(self, path: str, ids: int, hit: int, total_s: float | None = None) -> str:
        total = (self.last - self.t0) if total_s is None else total_s
        submit_s = self.submit_s
        named = submit_s + sum(self.stage.values())
        parts = " ".join(f"{k}={self.stage[k] * 1e3:.1f}" for k in STAGES)
        sub = " ".join(f"{k}={self.part[k] * 1e3:.1f}" for k in SUBMIT_PARTS)
        return (
            f"fn_ttft path={path} ids={ids} hit={hit} segs={self.segs} | submit={submit_s * 1e3:.1f} "
            f"{parts} (submit: {sub}) other={(total - named) * 1e3:.1f} "
            f"total={total * 1e3:.1f} ms"
        )

    def log(self, path: str, ids: int, hit: int, total_s: float | None = None) -> None:
        logger.info(self.line(path, ids, hit, total_s))
