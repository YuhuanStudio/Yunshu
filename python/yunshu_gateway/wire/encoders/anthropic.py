"""Canonical events -> Anthropic Messages stream events, as data (dicts before serialization).

``AnthropicEncoder`` owns the block state (which block is open, the next index) and the usage /
stop-reason bookkeeping of one streamed message. The router serializes each returned dict with
``to_sse``; a server-tool loop can rewrite the dicts or inject its own blocks (``emit_block``) first.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from typing import Any

from yunshu_engine.tool_format import TRUNCATED_REASONS

from ... import tool_echo
from ...usage_shapes import clamp_detail
from ...x_yunshu import stamp_event
from ..events import Event, OutputState

_TOOL_ARG_CHUNK = 4096  # input_json_delta frame size (the whole call is known; 8-char frames cost ~100x SSE sends)

# Internal finish reason -> Anthropic stop_reason
FINISH_REASON_MAP = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    # Output cut short by the engine (the request's `timeout`, the memory guard) is
    # "max_tokens", never "end_turn": a truncated answer must not look finished. (The chat
    # route maps the same reasons to "length".)
    "timeout": "max_tokens",
    "memory_limit": "max_tokens",
    "memory_exceeded": "max_tokens",
}


def map_stop_reason(
    finish_reason: str | None,
    matched_stop: str | None = None,
    has_tool_calls: bool = False,
) -> str:
    """Map internal finish_reason to Anthropic stop_reason. A truncated message is
    ``max_tokens`` even with complete tool_use blocks in it."""
    if finish_reason in TRUNCATED_REASONS and not matched_stop:
        return "max_tokens"
    if has_tool_calls:
        return "tool_use"
    if matched_stop:
        return "stop_sequence"
    if finish_reason in FINISH_REASON_MAP:
        return FINISH_REASON_MAP[finish_reason]
    return "end_turn"


def to_sse(event: dict) -> str:
    """One stream event dict as an SSE frame (the event name is the dict's ``type``)."""
    stamp_event(event)
    return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"


def _stop(index: int, *, incomplete: bool = False) -> dict:
    event = {"type": "content_block_stop", "index": index}
    if incomplete:
        event["incomplete"] = True
    return event


class AnthropicEncoder:
    """Stateful encoder of one message stream.

    ``cache_split(input_tokens, cached_tokens) -> (input, cache_creation, cache_read)`` is the
    request's prompt-cache accounting; ``stop`` the request's stop sequences.
    """

    def __init__(
        self,
        *,
        message_id: str,
        model: str,
        cache_split: Callable[[int, int], tuple[int, int, int]],
        tool_arg_chunk: int = _TOOL_ARG_CHUNK,
        toolsets: dict[str, str] | None = None,
        resumption: bool = False,
    ):
        # member tools of a declared toolset: their tool_use blocks name it
        self._toolsets = toolsets or {}
        self.resumption = resumption
        self.message_id = message_id
        self.model = model
        self._cache_split = cache_split
        self._chunk = tool_arg_chunk
        # the next block index; the open blocks (each remembers the index it opened at)
        self.block_index = 0
        self.thinking_open = False
        self._thinking_idx = 0
        self.text_open = False
        self._text_idx = 0
        self.tool_open = False
        self._tool_idx = 0
        # a tool_use block that is receiving its input (its call id), while the model writes it
        self._live_tool: str | None = None
        self._tool_sent = 0
        self._tool_json = ""
        self.has_tool_calls = False
        self.message_started = False
        # running totals (read by the router for metrics)
        self.input_tokens = 0
        self.output_tokens = 0
        self.cached_tokens = 0
        self.reasoning_tokens = 0
        self.matched_stop: str | None = None
        self._finish_reason: str | None = None

    # ---- block helpers --------------------------------------------------------
    def _open_text(self) -> list[dict]:
        if self.text_open:
            return []
        self.text_open = True
        self._text_idx = self.block_index
        return [
            {
                "type": "content_block_start",
                "index": self.block_index,
                "content_block": {"type": "text", "text": ""},
            }
        ]

    def _close_tool(self) -> list[dict]:
        """Stop the tool_use block still open (its input was streamed, maybe not to its end)."""
        if not self.tool_open:
            return []
        self.tool_open, self._live_tool = False, None
        out = [_stop(self._tool_idx)]
        self.block_index += 1
        return out

    def _open_tool(self, tool: Any) -> list[dict]:
        """A new tool_use block: close whatever is open, then start it with an empty input."""
        out = self._close_tool()
        if self.text_open or self.thinking_open:
            out.append(_stop(self.block_index))
            self.block_index += 1
            self.text_open = self.thinking_open = False
        self.tool_open = True
        self._tool_idx = self.block_index
        tool_id = self._tool_id = f"toolu_{uuid.uuid4().hex[:24]}"
        block = {"type": "tool_use", "id": tool_id, "name": tool.name, "input": {}}
        if tool.name in self._toolsets:
            block["toolset_name"] = self._toolsets[tool.name]
        out.append(
            {
                "type": "content_block_start",
                "index": self.block_index,
                "content_block": block,
            }
        )
        return out

    def _input_delta(self, partial: str) -> dict:
        return {
            "type": "content_block_delta",
            "index": self._tool_idx,
            "delta": {"type": "input_json_delta", "partial_json": partial},
        }

    def _tool_use(self, tool: Any) -> list[dict]:
        """A whole call: its tool_use block, or what is left of the one already open."""
        live = self._live_tool is not None and self._live_tool == getattr(
            tool, "id", None
        )
        out = [] if live else self._open_tool(tool)
        self.has_tool_calls = True
        # only a finished call is recorded: an open one has no arguments yet, a cut one never gets them
        tool_echo.remember(self._tool_id, tool.name, tool.arguments or "{}")
        sent = self._tool_sent if live else 0
        args = (tool.arguments or "{}")[sent:]
        for i in range(0, len(args), self._chunk):
            out.append(self._input_delta(args[i : i + self._chunk]))
        out.extend(self._close_tool())
        return out

    def emit_block(self, block: dict, deltas: list[dict] | None = None) -> list[dict]:
        """A whole block the caller built (a server tool's use / result): start, its deltas, stop,
        at the next index. Any open text / thinking block is closed first."""
        out = self._close_reasoning_and_text()
        index = self.block_index
        out.append(
            {"type": "content_block_start", "index": index, "content_block": block}
        )
        for delta in deltas or []:
            out.append({"type": "content_block_delta", "index": index, "delta": delta})
        out.append(_stop(index))
        self.block_index += 1
        return out

    def _close_reasoning_and_text(self) -> list[dict]:
        out: list[dict] = []
        if self.text_open or self.thinking_open:
            out.append(_stop(self.block_index))
            self.block_index += 1
            self.text_open = self.thinking_open = False
        return out

    # ---- the message ----------------------------------------------------------
    def message_start(self) -> dict:
        """Built once, when the first engine output arrives (so the cache split is accurate)."""
        self.message_started = True
        inp, creation, read = self._cache_split(self.input_tokens, self.cached_tokens)
        return {
            "type": "message_start",
            "message": {
                "id": self.message_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": self.model,
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {
                    "input_tokens": inp,
                    "output_tokens": 0,
                    "cache_creation_input_tokens": creation,
                    "cache_read_input_tokens": read,
                    "service_tier": "standard",
                },
            },
        }

    def _sync(self, st: OutputState) -> None:
        self.output_tokens = st.stream_tokens
        self.reasoning_tokens = st.stream_reasoning
        self.matched_stop = st.matched_stop
        self.input_tokens = self.input_tokens or st.prompt_tokens
        self.cached_tokens = st.cached_tokens
        self._finish_reason = st.finish_reason

    def feed(self, ev: Event, st: OutputState) -> list[dict]:
        """The stream events one canonical event produces (``st`` is the pipeline's running state)."""
        self._sync(st)
        out: list[dict] = []
        kind = ev.kind
        if kind == "start":
            out.append(self.message_start())
        elif kind == "reasoning":
            if not ev.text:
                return out
            if not self.thinking_open:
                # Control-channel thoughts may follow visible text. Finish
                # that text block before assigning the next index, otherwise
                # a Messages accumulator replaces it with the thinking block.
                if self.text_open:
                    out.append(_stop(self._text_idx))
                    self.block_index += 1
                    self.text_open = False
                out.append(
                    {
                        "type": "content_block_start",
                        "index": self.block_index,
                        "content_block": {
                            "type": "thinking",
                            "thinking": "",
                            "signature": "",
                        },
                    }
                )
                self._thinking_idx = self.block_index
                self.thinking_open = True
            out.append(
                {
                    "type": "content_block_delta",
                    "index": self.block_index,
                    "delta": {"type": "thinking_delta", "thinking": ev.text},
                }
            )
        elif kind in ("text", "token") and not ev.flushed:
            if not ev.raw:
                return out
            # visible text closes the reasoning block (even a token the streamer buffers)
            if self.thinking_open and not self.text_open:
                out.append(_stop(self.block_index))
                self.block_index += 1
                self.thinking_open = False
            if kind == "token":
                return out
            out.extend(self._open_text())
            if ev.text:
                out.append(self._text_delta(ev.text))
        elif kind == "text":  # released by the end-of-stream flush
            out.extend(self._open_text())
            out.append(self._text_delta(ev.text))
        elif kind == "tool_start":
            out.extend(self._open_tool(ev.tool))
            self._live_tool, self._tool_sent = ev.tool.id, 0
            self._tool_json = ""
        elif kind == "tool_args":
            if self._live_tool is not None:
                self._tool_sent += len(ev.text)
                if self.resumption:
                    self._tool_json += ev.text
                out.append(self._input_delta(ev.text))
        elif kind == "tool_end":
            out.extend(self._close_tool())
        elif kind == "tool_call":
            out.extend(self._tool_use(ev.tool))
        return out

    def _text_delta(self, text: str) -> dict:
        return {
            "type": "content_block_delta",
            "index": self.block_index,
            "delta": {"type": "text_delta", "text": text},
        }

    def _ensure_block(self) -> list[dict]:
        """Every message has at least one content block: a text block when nothing was opened
        (never thinking: thinking blocks appear only when the model reasoned)."""
        if self.text_open or self.thinking_open or self.tool_open:
            return []
        return self._open_text()

    def close_open(self) -> list[dict]:
        """Stop every block still open (tool, text, thinking), each at its own index."""
        out: list[dict] = []
        if self.tool_open:
            out.append(_stop(self._tool_idx))
        if self.text_open:
            out.append(_stop(self._text_idx))
        if self.thinking_open:
            out.append(_stop(self._thinking_idx))
        return out

    def abort(self) -> list[dict]:
        """An error ended the stream: message_start if never sent, an empty block when none was
        opened, every open block closed. No message_delta (it would announce a stop_reason for a
        message that failed); the caller appends the terminal error event."""
        out: list[dict] = []
        if not self.message_started:
            out.append(self.message_start())
        out.extend(self._ensure_block())
        out.extend(self.close_open())
        return out

    def finish(self, st: OutputState) -> list[dict]:
        """The end of a completed stream: message_start if never sent, an empty block when none
        was opened, the open block closed, then message_delta with the stop reason and usage."""
        self.output_tokens = st.stream_tokens
        self.reasoning_tokens = st.stream_reasoning
        self.matched_stop = st.matched_stop
        out: list[dict] = []
        if not self.message_started:
            out.append(self.message_start())
        had_open = self.tool_open or self.text_open or self.thinking_open
        out.extend(self._ensure_block())
        matched = self.matched_stop
        stop_reason = (
            "max_tokens"
            if st.truncated
            else map_stop_reason(
                self._finish_reason, matched, has_tool_calls=self.has_tool_calls
            )
        )
        incomplete = self.resumption and stop_reason == "max_tokens" and had_open
        # a tool_use block pending here closes before message_delta (spec ordering)
        closing_index = self.block_index
        if self.tool_open:
            tool_incomplete = incomplete
            if tool_incomplete:
                try:
                    json.loads(self._tool_json)
                    tool_incomplete = False
                except (ValueError, TypeError):
                    pass
            out.append(_stop(self._tool_idx, incomplete=tool_incomplete))
            self.tool_open = False
        if self.text_open or self.thinking_open:
            out.append(_stop(closing_index, incomplete=incomplete))
            self.text_open = self.thinking_open = False

        # Cumulative usage, as the final message reports it: the prompt split is restated here
        # because message_start went out with whatever the first engine output knew.
        d_input, d_creation, d_read = self._cache_split(
            self.input_tokens, self.cached_tokens
        )
        # the engine's count is exact and already excludes a trimmed stop string
        self.output_tokens = (
            st.engine_completion
            if matched and st.engine_completion
            else max(self.output_tokens, st.engine_completion)
        )
        self.reasoning_tokens = max(self.reasoning_tokens, st.reasoning_tokens)
        usage: dict[str, Any] = {
            "input_tokens": d_input,
            "cache_creation_input_tokens": d_creation,
            "cache_read_input_tokens": d_read,
            "output_tokens": self.output_tokens,
        }
        if self.reasoning_tokens > 0:
            usage["output_tokens_details"] = {
                "reasoning_tokens": clamp_detail(
                    self.reasoning_tokens, self.output_tokens
                )
            }
        out.append(
            {
                "type": "message_delta",
                "delta": {
                    "stop_reason": stop_reason,
                    "stop_sequence": matched,
                },
                "usage": usage,
            }
        )
        if self.resumption and stop_reason == "max_tokens":
            out[-1]["delta"]["stop_details"] = {
                "type": "max_tokens",
                "resumption": {"type": "unavailable"},
            }
        return out

    @staticmethod
    def message_stop() -> dict:
        return {"type": "message_stop"}


class AnthropicBody:
    """The non-stream message: the :class:`AnthropicEncoder` event stream folded (what an SDK's
    stream accumulator does).

    ``add`` every event; ``message(...)`` is the Messages response. ``thinking_placeholder`` adds the
    empty thinking block a request that injected a reasoning instruction expects when the model
    stayed silent; ``logprobs`` (already formatted) ride on the first text block."""

    def __init__(self, *, thinking_placeholder: bool = False):
        self._placeholder = thinking_placeholder
        self._blocks: dict[int, dict] = {}
        self._json: dict[int, str] = {}
        self.stop_reason: str | None = None
        self.stop_sequence: str | None = None
        self.stop_details: dict | None = None
        self.usage: dict[str, Any] = {}
        self.logprobs: list[dict] | None = None

    def add(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "content_block_start":
            index = event["index"]
            self._blocks[index] = dict(event["content_block"])
            self._json[index] = ""
        elif kind == "content_block_delta":
            index, delta = event["index"], event["delta"]
            block = self._blocks.get(index)
            if block is None:
                return
            dtype = delta.get("type")
            if dtype == "text_delta":
                block["text"] = block.get("text", "") + delta["text"]
            elif dtype == "thinking_delta":
                block["thinking"] = block.get("thinking", "") + delta["thinking"]
            elif dtype == "input_json_delta":
                self._json[index] += delta["partial_json"]
        elif kind == "content_block_stop" and event.get("incomplete"):
            self._blocks.pop(event["index"], None)
        elif kind == "message_delta":
            self.stop_reason = event["delta"].get("stop_reason")
            self.stop_sequence = event["delta"].get("stop_sequence")
            self.stop_details = event["delta"].get("stop_details")
            self.usage = event.get("usage") or {}

    def content(self) -> list[dict]:
        out: list[dict] = []
        for index in sorted(self._blocks):
            block = dict(self._blocks[index])
            if block.get("type") == "tool_use":
                try:
                    block["input"] = json.loads(self._json[index] or "{}")
                except (json.JSONDecodeError, TypeError):
                    block["input"] = {}
            out.append(block)
        if any(b["type"] == "tool_use" for b in out):
            # per the Anthropic spec an empty text block is omitted when tool_use is present
            out = [
                b for b in out if b["type"] != "text" or (b.get("text") or "").strip()
            ]
        if self._placeholder and not any(b["type"] == "thinking" for b in out):
            out.insert(0, {"type": "thinking", "thinking": "", "signature": ""})
        if self.logprobs:
            for b in out:
                if b["type"] == "text":
                    b["logprobs"] = self.logprobs
                    break
        return out

    def message(self, *, message_id: str, model: str) -> dict:
        result = {
            "id": message_id,
            "type": "message",
            "role": "assistant",
            "content": self.content(),
            "model": model,
            "stop_reason": self.stop_reason,
            "stop_sequence": self.stop_sequence,
            "usage": {**self.usage, "service_tier": "standard"},
        }
        if self.stop_details is not None:
            result["stop_details"] = self.stop_details
        return result
