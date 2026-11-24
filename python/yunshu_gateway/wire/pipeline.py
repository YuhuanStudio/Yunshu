"""One protocol-independent view of an engine stream, shared by the chat, responses and
anthropic routers.

``OutputEvents`` iterates ``engine.generate_stream`` and yields typed :class:`Event` objects while
owning the state every router used to track on its own with ``nonlocal`` variables: engine error
raising, usage tallies, finish reason, reasoning vs text routing, ``ToolCallStreamer`` routing, the
raw text buffers and (until the engine reports the trimmed count itself) the stop-sequence
handling. The routers keep only a thin encoder: SSE chunk, Responses item or Anthropic block.

Event kinds:

``start``       first engine output (usage already folded in; Anthropic's message_start hangs on it)
``reasoning``   a reasoning-state token (``text`` may be empty on a final or keep-alive output)
``text``        visible text: a raw token, or a clean piece the tool streamer released
``logprobs``    a target report the tool streamer separated from its text (chat only uses it)
``tool_start`` / ``tool_args`` / ``tool_call``   the streamer's tool-call stages
``text`` / ``tool_*`` events from the end-of-stream flush carry ``flushed=True``.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from typing import Any

from .events import MAX_TEXT_BUFFER, TRUNCATE_KEEP, Event, OutputState, StopScan

logger = logging.getLogger(__name__)


class OutputEvents:
    """Async iterator of :class:`Event` over an engine output stream.

    ``tool_streamer``  routes visible text through a ToolCallStreamer.
    ``want_logprobs``  with a tool streamer, a target report is split off as its own event.
    ``keep_all_text``  keep the whole visible text (final json_schema validation needs it).
    ``scan_stop``      Anthropic's gateway-side stop scan (a list of sequences).
    ``drop_tool_calls``  tool_choice "none": the streamer strips call markup but no call event is emitted.
    ``on_error``       maps an engine error string to the exception to raise.
    ``count_tokens``   text -> token count, used to correct the count when a stop string is
                       trimmed from the visible text (the engine counts through the string).
    ``stop``           the request's stop strings (for that correction).
    """

    def __init__(
        self,
        stream: AsyncIterator,
        *,
        tool_streamer: Any = None,
        want_logprobs: bool = False,
        keep_all_text: bool = False,
        scan_stop: list[str] | None = None,
        on_error: Callable[[str], Exception] | None = None,
        count_tokens: Callable[[str], int] | None = None,
        stop: list[str] | None = None,
        on_output: Callable[[OutputState], None] | None = None,
        drop_tool_calls: bool = False,
    ):
        self._drop_tools = drop_tool_calls
        self._stream = stream
        self._streamer = tool_streamer
        self._want_lp = want_logprobs
        self._keep_all = keep_all_text
        self._scan = StopScan(scan_stop) if scan_stop else None
        self._on_error = on_error
        self._count = count_tokens
        self._stop = stop
        self._on_output = on_output
        self.state = OutputState()

    # ---- state ----------------------------------------------------------------
    def _fold(self, out: Any) -> bool:
        s = self.state
        if out.prompt_tokens:
            s.prompt_tokens = out.prompt_tokens
        if out.reasoning_tokens:
            s.reasoning_tokens = max(s.reasoning_tokens, out.reasoning_tokens)
        if out.cached_tokens:
            s.cached_tokens = max(s.cached_tokens, out.cached_tokens)
        s.engine_completion = max(s.engine_completion, out.completion_tokens or 0)
        reasoning = getattr(out, "current_state", None) == "reasoning"
        text = out.token_text or ""
        if out.completion_tokens:
            s.completion_tokens = max(s.completion_tokens, out.completion_tokens)
        elif text and not reasoning:
            s.completion_tokens += 1
        if out.finish_reason is not None:
            s.finish_reason = out.finish_reason
            if getattr(out, "stopped_by_stop_sequence", False):
                s.stopped_by_stop_sequence = True
        return reasoning

    def _append_text(self, text: str) -> None:
        s = self.state
        s.text += text
        if not self._keep_all and len(s.text) > MAX_TEXT_BUFFER:
            logger.error("streaming text buffer exceeded 1MB — truncating")
            s.text = s.text[-TRUNCATE_KEEP:]

    async def aclose(self) -> None:
        """Close the engine stream under this iterator (the engine's own cleanup runs)."""
        close = getattr(self._stream, "aclose", None)
        if close is not None:
            await close()

    # ---- iteration -------------------------------------------------------------
    async def __aiter__(self):
        s = self.state
        started = False
        async for out in self._stream:
            if getattr(out, "error", None):
                err = str(out.error)
                raise (self._on_error(err) if self._on_error else _engine_error(err))
            reasoning = self._fold(out)
            text = out.token_text or ""
            final = out.finish_reason is not None
            if self._on_output is not None:
                self._on_output(s)
            if not started:
                started = True
                yield Event("start", output=out)
            if text:
                if reasoning:
                    s.thinking += text
                    s.stream_tokens += 1
                    s.stream_reasoning = max(s.stream_reasoning + 1, s.reasoning_tokens)
                else:
                    self._append_text(text)
            lp = getattr(out, "logprobs", None)
            if reasoning:
                yield Event("reasoning", text, lp, final, raw=text, output=out)
                continue
            for ev in self._visible(out, text, lp, final):
                yield ev
        if self._streamer is not None:
            for so in self._streamer.flush():
                for ev in self._tool_event(so, flushed=True):
                    yield ev
        self._correct_stop_count()

    def _visible(self, out: Any, text: str, lp: Any, final: bool):
        s = self.state
        scan = self._scan
        if scan is not None and text and s.matched_stop:
            yield Event("text", "", None, final, raw=text, suppressed=True, output=out)
            return
        if text:
            s.stream_tokens += 1
        if self._streamer is not None and lp and self._want_lp:
            # the parser can buffer a token or emit several tool deltas: send the target
            # report once, independently of those deltas
            yield Event("logprobs", logprobs=lp, final=final, output=out)
            lp = None
            if not text:
                return
        if self._streamer is not None and text:
            # one marker per visible token: a token the streamer only buffers still closes
            # a reasoning block in the Anthropic encoder
            yield Event("token", raw=text, final=final, output=out)
            for so in self._streamer.process_token(text):
                yield from self._tool_event(so, raw=text, final=final, out=out)
            return
        if scan is not None and text:
            piece, s.stream_tokens = self._scan_piece(text, s.stream_tokens)
            yield Event(
                "text",
                piece,
                lp,
                final,
                raw=text,
                suppressed=False,
                output=out,
            )
            return
        yield Event("text", text, lp, final, raw=text, output=out)

    def _scan_piece(self, piece: str, tokens: int) -> tuple[str, int]:
        scan = self._scan
        assert scan is not None
        out, tokens = scan.feed(piece, tokens)
        self.state.matched_stop = scan.matched
        return out, tokens

    def _tool_event(self, so, *, flushed=False, raw="", final=False, out=None):
        s = self.state
        if so.text:
            text = so.text
            if self._scan is not None:
                if flushed:
                    # text the streamer held back until the end: scanned like any other, but it
                    # is not a token, so the token count stays
                    text, _ = self._scan_piece(text, s.stream_tokens)
                else:
                    text, s.stream_tokens = self._scan_piece(text, s.stream_tokens)
            yield Event(
                "text", text, None, final, flushed, True, raw=so.text, output=out
            )
        elif self._drop_tools and (
            getattr(so, "tool_call_start", None)
            or getattr(so, "tool_call_args_delta", None)
            or getattr(so, "tool_call", None)
        ):
            return
        elif getattr(so, "tool_call_start", None):
            yield Event(
                "tool_start",
                tool=so.tool_call_start,
                final=final,
                flushed=flushed,
                output=out,
            )
        elif getattr(so, "tool_call_args_delta", None):
            yield Event(
                "tool_args",
                so.tool_call_args_delta,
                final=final,
                flushed=flushed,
                output=out,
            )
        elif getattr(so, "tool_call", None):
            yield Event(
                "tool_call", tool=so.tool_call, final=final, flushed=flushed, output=out
            )

    def _correct_stop_count(self) -> None:
        """The engine counts tokens through a stop string it trims; OpenAI-style usage excludes
        them. Transitional: replaced by the engine's own trimmed count."""
        s = self.state
        if not (self._stop and s.finish_reason == "stop"):
            return
        for seq in self._stop:
            if seq and seq in s.text:
                s.text = s.text[: s.text.find(seq)]
                if self._count is not None:
                    try:
                        correct = self._count(s.text)
                        if correct < s.completion_tokens:
                            s.completion_tokens = correct
                    except Exception:
                        pass
                break


def _engine_error(message: str) -> Exception:
    from ..error_envelope import EngineStreamError

    return EngineStreamError(message)
