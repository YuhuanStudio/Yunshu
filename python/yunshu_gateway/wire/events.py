"""Canonical event model of the output module: what the pipeline turns an engine stream into and every encoder reads.

See ``pipeline.py`` for the processing and docs/research/arch/OUTPUT_MODULE.md for the design.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

MAX_TEXT_BUFFER = 1 * 1024 * 1024
TRUNCATE_KEEP = 512 * 1024


@dataclass
class Event:
    kind: str
    text: str = ""
    # the engine's raw per-token report (chat / responses format it themselves)
    logprobs: Any = None
    final: bool = False  # the engine output carried a finish reason
    flushed: bool = False  # produced by the end-of-stream tool-streamer flush
    via_tool: bool = False  # text the tool streamer released (not a raw token)
    raw: str = ""  # the engine token text this event came from
    suppressed: bool = False  # text after a matched stop sequence (scan mode)
    tool: Any = None  # streamer output for tool_* events
    output: Any = None


@dataclass
class OutputState:
    prompt_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    # completion tokens as chat / responses report them: the engine's cumulative count, else one
    # per visible token the engine gave no count for
    completion_tokens: int = 0
    # the engine's cumulative count only (no fallback), Anthropic's "engine_completion"
    engine_completion: int = 0
    finish_reason: str | None = None
    stopped_by_stop_sequence: bool = False
    text: str = ""  # raw visible text (reasoning excluded)
    thinking: str = ""
    # tokens as the stream showed them (Anthropic's running output_tokens / reasoning count)
    stream_tokens: int = 0
    stream_reasoning: int = 0
    matched_stop: str | None = None


class StopScan:
    """Gateway-side stop-string scan over the text a stream emits (Anthropic's surface).

    The engine already trims a stop string and returns finish_reason "stop"; this is the second
    line for an engine that hands the string through. It trims the emitted text at the match,
    remembers which sequence fired and backs the token count out by the tokens the stop spans.
    """

    def __init__(self, stop: list[str]):
        self.stop = stop
        self.buf = ""
        self.boundaries: list[int] = []
        self.matched: str | None = None

    def feed(self, piece: str, tokens: int) -> tuple[str, int]:
        """Return (text to emit, adjusted token count)."""
        prev = len(self.buf)
        self.buf += piece
        if len(self.buf) > MAX_TEXT_BUFFER:
            logger.error("streaming text exceeded 1MB — truncating")
            self.buf = self.buf[-TRUNCATE_KEEP:]
        self.boundaries.append(len(self.buf))
        hit = False
        for seq in self.stop:
            if seq in self.buf:
                self.buf = self.buf[: self.buf.find(seq)]
                self.matched = seq
                hit = True
                break
        if not hit:
            return piece, tokens
        safe_end = len(self.buf)
        trim = 0
        for b in reversed(self.boundaries):
            if b > safe_end:
                trim += 1
            else:
                break
        safe_len = len(self.buf) - prev
        if trim == 0 and safe_len == 0:
            trim = 1
        tokens = max(0, tokens - trim)
        return (piece[:safe_len] if safe_len > 0 else ""), tokens
