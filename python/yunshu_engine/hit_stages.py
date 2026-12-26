"""One log line per request that splits the host time before its first token into stages.

perf_counter only (no mx.eval, no sync): the runner thread calls ``begin`` when it admits a
request, the stages below add their elapsed time, and ``finish`` logs one line when the first
token is out. The stage times let a pilot attribute TTFT (they sum to the admit-to-first-token
span within the unlisted remainder printed as ``other``).

Line: ``turn stages: ids=N hit=M | standing=a vocab=b add=c (lookup=d plan=e boundaries=f hash=g
window=h) wait_first=i emit=j other=k total=t ms`` where ``add`` is ``RoundDriver.add`` (lookup
and plan run inside it; boundaries and hash run inside those), ``wait_first`` is from the end
of ``add`` to the first token (the tail prefill and its first sampling), ``emit`` is the hand-off
of the first token to the consumer.
"""

from __future__ import annotations

import contextlib
import logging
import time

logger = logging.getLogger(__name__)

_REC: dict | None = None
_NAMES = (
    "standing",
    "vocab",
    "add",
    "lookup",
    "plan",
    "boundaries",
    "hash",
    "window",
    "flush",
    "build",
    "admit",
    "salt",
    "tail",
)
# parts of ``lookup`` (SPEC-69 part 3: an SSD hit's lookup was 138-168 ms on the driver thread, in no finer
# stage; SPEC-131 item 5: a 357K-token lookup spent 1.3 s with none of the five naming it, so the rest of
# the lookup is named too). Printed after the line, in the order the lookup runs them.
LOOKUP_PARTS = (
    "policy",  # the request's own cache plan, rendered for this prompt
    "dtail",  # the previous reply's cache
    "choose",  # what the reply cache costs beside the candidate search
    "points",  # the checkpoints the plan may restore
    "array",  # the prompt as one array, once
    "probe",  # how long the stored prefix reaches
    "key",  # a candidate's own hash
    "refuse",  # deciding a candidate is not acceptable, and undoing a restore
    "exact",  # the restore itself (it copies the KV)
    "touch",  # the boundary's retention
    "fits",  # the restored state's indexer checked on the device (one sync)
)
# parts of ``standing`` (the admission-time reply-cache hand-over) and of ``dtail`` inside it
# (SPEC-135: together they were 98-575 ms of a warm turn at 100-200K in one figure each).
# Printed after the line, like the lookup's.
STANDING_PARTS = (
    "stand_offer",  # the live cache handed to the follow-up in place, no copy
    "stand_copy",  # the reply stored into the APC (a copy)
    "snapshot",  # the reply cache cut into rows
    "offer",  # the hand-over or the store itself
    "window",  # the drafter's context window
    "reach",  # this prompt compared against the standing reply's ids
    "digests",  # one prompt digest per stored reply
)


def begin(owner: int | None = None) -> None:
    """Start a record for ``owner`` (the request being admitted): the next admission replaces it, so
    ``finish`` only reports it for the same owner (with several rows, another row's first token is not its)."""
    global _REC
    _REC = {"t0": time.perf_counter(), "owner": owner, "marks": {}}


def active() -> bool:
    return _REC is not None


def add(name: str, seconds: float) -> None:
    rec = _REC
    if rec is not None:
        rec[name] = rec.get(name, 0.0) + seconds


@contextlib.contextmanager
def stage(name: str):
    if _REC is None:
        yield
        return
    t = time.perf_counter()
    try:
        yield
    finally:
        add(name, time.perf_counter() - t)


def mark(name: str) -> None:
    """Remember a point in time (``add_end``) for ``finish``."""
    rec = _REC
    if rec is not None:
        rec["marks"][name] = time.perf_counter()


def finish(
    ids: int, hit: int, emit_s: float, owner: int | None = None
) -> dict[str, float] | None:
    """Log and clear the record (first token handed out). Returns every stage in ms (whatever ``add`` /
    ``stage`` measured, plus wait_first, emit, other, total) for the request's stats; None when no record."""
    global _REC
    rec = _REC
    if rec is None or rec["owner"] != owner:
        return None
    _REC = None
    now = time.perf_counter()
    total = now - rec["t0"]
    wait = now - emit_s - rec["marks"]["add_end"] if "add_end" in rec["marks"] else 0.0
    listed = sum(rec.get(k, 0.0) for k in ("standing", "vocab", "add")) + wait + emit_s
    stages = {
        k: round(v * 1e3, 3)
        for k, v in rec.items()
        if k not in ("t0", "owner", "marks")
    }
    stages.update(
        wait_first=round(wait * 1e3, 3),
        emit=round(emit_s * 1e3, 3),
        other=round((total - listed) * 1e3, 3),
        total=round(total * 1e3, 3),
    )
    ms = lambda k: rec.get(k, 0.0) * 1e3  # noqa: E731
    logger.info(
        "turn stages: ids=%d hit=%d | standing=%.1f vocab=%.1f add=%.1f (lookup=%.1f "
        "plan=%.1f boundaries=%.1f hash=%.1f window=%.1f; flush=%.1f build=%.1f admit=%.1f salt=%.1f tail=%.1f) wait_first=%.1f emit=%.1f "
        "other=%.1f total=%.1f ms",
        ids,
        hit,
        ms("standing"),
        ms("vocab"),
        ms("add"),
        ms("lookup"),
        ms("plan"),
        ms("boundaries"),
        ms("hash"),
        ms("window"),
        ms("flush"),
        ms("build"),
        ms("admit"),
        ms("salt"),
        ms("tail"),
        wait * 1e3,
        emit_s * 1e3,
        (total - listed) * 1e3,
        total * 1e3,
    )
    parts = [f"{k}={ms(k):.1f}" for k in LOOKUP_PARTS if k in rec]
    if parts:
        logger.info("lookup parts: %s ms", " ".join(parts))
    stood = [f"{k}={ms(k):.1f}" for k in STANDING_PARTS if k in rec]
    if stood:
        logger.info("standing parts: %s ms", " ".join(stood))
    return stages
