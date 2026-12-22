"""Canonical event model of the output module: what the pipeline turns an engine stream into and every encoder reads.

See ``pipeline.py`` for the processing and docs/research/arch/OUTPUT_MODULE.md for the design.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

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
    # an unfinished tool call was dropped from a cut output: the response did not end normally
    call_cut: bool = False
