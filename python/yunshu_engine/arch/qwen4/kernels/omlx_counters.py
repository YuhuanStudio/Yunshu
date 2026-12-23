# SPDX-License-Identifier: Apache-2.0
"""Engagement counters for the Qwen4 oMLX decode path (YUNSHU_QWEN4_OMLX_DECODE).

Counts what the path did on served traffic: HC calls on 1-row and (when enabled) multi-row inputs, routed
window-MoE calls, and every decline or fallback by kind and reason. Logs one ``qwen4_omlx_counters``
line every ``LOG_EVERY`` decode steps and one at each request end. With the flag on, a request of at least
MIN_TOKENS tokens that ends with no oMLX call in a process that ran 1-row steps logs ``ENGAGEMENT FAIL``.
"""

from __future__ import annotations

import logging
import threading
from collections import Counter

from yunshu_engine import engagement, settings

logger = logging.getLogger(__name__)

LOG_EVERY = 200
MIN_TOKENS = 200
_REASON_CHARS = 80


def enabled() -> bool:
    return bool(settings.get("YUNSHU_QWEN4_OMLX_DECODE"))


class OmlxCounters:
    def __init__(self, log_every: int = LOG_EVERY):
        self.log_every = log_every
        self._lock = threading.Lock()
        self.hc_multirow = 0
        self.hc_1row = 0
        self.hc_draft = 0  # the MTP head's HCs: kept out of hc_1row so a main-path failure is not masked
        self.moe_1row = 0
        self.moe_window = 0
        self.moe_window_rows = 0
        self.steps = 0
        self.single_steps = 0  # steps with one packed row: the only ones the path takes
        self.declines: Counter[str] = Counter()

    def hc(self, rows: int) -> None:
        with self._lock:
            if rows >= 2:
                self.hc_multirow += 1
            else:
                self.hc_1row += 1

    def hc_draft_call(self) -> None:
        with self._lock:
            self.hc_draft += 1

    def moe_one_row(self) -> None:
        with self._lock:
            self.moe_1row += 1

    def window_moe(self, rows: int) -> None:
        with self._lock:
            self.moe_window += 1
            self.moe_window_rows += rows

    def decline(self, kind: str, reason: str) -> None:
        key = f"{kind}: {reason}"[:_REASON_CHARS]
        with self._lock:
            self.declines[key] += 1

    def line(self) -> str:
        with self._lock:
            declines = dict(sorted(self.declines.items()))
            return (
                f"qwen4_omlx_counters steps={self.steps} hc_1row={self.hc_1row} hc_multirow={self.hc_multirow} hc_draft={self.hc_draft} "
                f"moe_1row={self.moe_1row} "
                f"moe_window={self.moe_window} moe_window_rows={self.moe_window_rows} "
                f"declines={declines}"
            )

    def step(self, on: bool, rows: int = 1) -> None:
        """One decode step; logs the counter line every ``log_every`` steps when the flag is on."""
        with self._lock:
            self.steps += 1
            self.single_steps += rows == 1
            due = self.steps % self.log_every == 0
        if on and due:
            logger.info(self.line())

    def request_end(self, *, on: bool, mtp: bool, tokens: int = 0) -> None:
        """Logs the counter line at request end; flags a silent MTP request with no window-MoE call."""
        if not on:
            return
        logger.info(self.line())
        engaged = self.moe_window + self.moe_1row + self.hc_1row + self.hc_multirow
        if (
            tokens >= MIN_TOKENS and engaged == 0 and self.single_steps > 0
        ):  # warm-up requests are shorter and not judged; a process that only ran multi-row steps is not either
            logger.error(
                "ENGAGEMENT FAIL: YUNSHU_QWEN4_OMLX_DECODE is on, a request of %d tokens ended and "
                "no oMLX decode path ran (%s)",
                tokens,
                self.line(),
            )


COUNTERS = OmlxCounters()


def _on_step(rows: int, batch) -> None:
    if getattr(batch, "omlx_decode", False):  # another family's step says nothing here
        COUNTERS.step(enabled(), rows)


def _on_request_end(*, mtp: bool, tokens: int, batch) -> None:
    if getattr(batch, "omlx_decode", False):
        COUNTERS.request_end(on=enabled(), mtp=mtp, tokens=tokens)


engagement.STEP_HOOKS.append(_on_step)
engagement.REQUEST_END_HOOKS.append(_on_request_end)
