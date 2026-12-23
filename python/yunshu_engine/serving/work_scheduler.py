"""CPU-only ordering for canonical prefill atoms and bounded decode quanta.

Estimates affect dispatch only. Cache lookup, token spans and sampling stay with
those requests' existing generators. After one overtaking atom, an interactive
waiter retains FIFO protection until its prefill completes. A selected atom that
enters its final 2048-token window finishes that episode through first-token
delivery before FIFO protection resumes; new arrivals cannot repeat the bypass.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

AGING_S = 10.0
MAX_PREFILL_SKIPS = 1
# Decode-first (vLLM chunked prefill, SGLang mixed batches): every running row
# advances alongside each prefill chunk. Separate generators cannot share a
# forward pass here, so a prefill atom of t seconds earns decode time
# DECODE_SHARE * t (parity), capped. The work is conserved: a short request
# that finishes inside the window costs the long prefill only its own decode
# time, but its tokens no longer trickle out one per 2048-token atom.
DECODE_SHARE = 1.0
# Only rows within their first DECODE_EARLY_TOKENS tokens (a tool call, a JSON
# answer, the start of a reply) get the generous share. Once every decoding row
# is past that, a long reply earns YUNSHU_DECODE_TAIL_SHARE (0.5), which bounds how much a
# long cold prefill is slowed by someone else's long generation.
# Measured (27B, `scripts/research/conc_probe.py` stagger: a 1500-token reply is running, a ~10K-token
# prompt arrives; one run each, 2026-10-24; decode speed varies ~30% run to run):
#   share 0.05: running row 2.5 tok/s during the newcomer's prefill, newcomer TTFT 5.98 s
#   share 0.25: running row 6.0 tok/s,                               newcomer TTFT 6.79 s (+13%)
#   share 0.50: running row 13.0 tok/s,                              newcomer TTFT 7.58 s (+27%)
# 0.25 more than doubles the running row's speed for a 13% later first token. The prefill atoms run at
# the same ~1,130 tok/s in every case: an apparent prefill crawl is a request waiting for its turn.
DECODE_EARLY_TOKENS = 48
DECODE_QUANTUM_MAX_S = 4.0
# A row that has just received its first token gets one burst of decode before
# the next prefill atom, so a short tool call or answer completes inside a
# single window instead of waiting for a second long atom (~2-3 s each).
DECODE_FIRST_BURST_S = 1.0
PRIMARY_HANDOFF_S = 0.10
# A speculative-lane slice with a peer group keeps stepping the lane until one real round ran (a step
# longer than SPEC_ROUND_S) or SPEC_SLICE_STEPS steps: its tokens leave one per step, and the peer's
# step in between would otherwise cap the lane row at the peer's token rate.
SPEC_ROUND_S = 0.008
SPEC_SLICE_STEPS = 40
# After a slice, a request still between templating and submit gets this long
# (at most PREPARE_WAIT_MAX times per episode, 48 ms in all) to reach the queue
# before the next prefill atom starts.
PREPARE_WAIT_S = 0.004
PREPARE_WAIT_MAX = 12
PREFILL_TOKEN_S = 0.00121
FIXED_S = 0.236


def decode_quantum(atom_s: float, early: bool = True) -> float:
    """Decode time owed to running rows after a prefill atom that took ``atom_s``."""
    if early:
        share = DECODE_SHARE
    else:
        from .. import settings

        share = settings.get("YUNSHU_DECODE_TAIL_SHARE")
    # No absolute floor: the old 75 ms floor (two 27B-class decode steps) owed rows of a small model (~1 ms steps) dozens of decode steps
    # after a 40 ms prefill step: a new 4K request on Qwen3.5-2B took 1.07 s beside two streams instead of 0.62 s (measured 2026-11-28).
    return min(DECODE_QUANTUM_MAX_S, share * atom_s)


@dataclass(frozen=True)
class Work:
    arrived: float
    last_service: float
    uncached_tokens: int
    priority: int = 0
    restore_s: float = 0.0
    skips: int = 0

    def key(self, now: float) -> tuple[float, ...]:
        waited = max(0.0, now - self.last_service)
        if waited >= AGING_S or (
            self.priority >= 0 and self.skips >= MAX_PREFILL_SKIPS
        ):
            return (0.0, self.arrived)
        service = FIXED_S + PREFILL_TOKEN_S * max(1, self.uncached_tokens)
        service += max(0.0, self.restore_s)
        # HRRN until bounded overtaking promotes an interactive prefill to FIFO.
        # Captured auxiliary work yields
        # until idle or aged. Smaller remaining work breaks equal ratios.
        return (
            1.0,
            float(self.priority < 0),
            -(1 + waited / service),
            service,
            self.arrived,
        )


class Policy:
    """The one place that says who may start and who is ahead. The gateway (``defer_auxiliary``, the queue
    position it reports) and the batch runner's slice loop both ask these functions; nothing else spells the rule."""

    # Priority below zero is auxiliary (captured companion traffic such as a title request).
    AUXILIARY_PRIORITY = -1
    # The captured client launches the title before the agent turn: this long a gateway-side wait keeps that
    # race out of the non-preemptible first prefill; then the poll interval until interactive work is idle.
    DEFER_GRACE_S = 0.5
    DEFER_POLL_S = 0.01

    @staticmethod
    def is_auxiliary(priority: int) -> bool:
        return priority < 0

    @staticmethod
    def may_start(priority: int, waited_s: float, interactive_present: bool) -> bool:
        """Interactive work always starts; auxiliary work waits while interactive work exists, until it has
        waited ``AGING_S`` (counted from arrival at the gateway, from the last service in the runner)."""
        return priority >= 0 or not interactive_present or waited_s >= AGING_S

    @staticmethod
    def blocks_later(priority: int, held_s: float) -> bool:
        """An interactive request held for memory for ``AGING_S`` is not overtaken: no later arrival is admitted
        until it is. A held auxiliary request blocks nobody."""
        return priority >= 0 and held_s >= AGING_S

    @staticmethod
    def interactive_present(priorities: Iterable[int], preparing: bool = False) -> bool:
        """True when any interactive request is queued or running; a call still preparing (no row yet) counts
        as interactive until its metadata arrives."""
        return preparing or any(p >= 0 for p in priorities)

    @staticmethod
    def is_ahead(
        priority: int, arrived: float, other_priority: int, other_arrived: float
    ) -> bool:
        """True when a request of (``other_priority``, ``other_arrived``) is served before one of
        (``priority``, ``arrived``): higher priority first, then arrival order."""
        return other_priority > priority or (
            other_priority == priority and other_arrived <= arrived
        )


POLICY = Policy()
