"""One protocol-independent view of an engine stream, shared by the chat, responses and
anthropic routers.

``OutputEvents`` iterates ``engine.generate_stream`` and yields typed :class:`Event` objects while
owning the state every router used to track on its own with ``nonlocal`` variables: engine error
raising, usage tallies, finish reason, reasoning vs text routing, ``ToolCallStreamer`` routing, the
raw text buffers; the stop string and its exact token count come from the engine
(``RequestOutput.matched_stop`` / ``completion_tokens``). The routers keep only a thin encoder: SSE chunk, Responses item or Anthropic block.

Event kinds:

``start``       first engine output (usage already folded in; Anthropic's message_start hangs on it)
``reasoning``   a reasoning-state token (``text`` may be empty on a final or keep-alive output)
``text``        visible text: a raw token, or a clean piece the tool streamer released
``logprobs``    a target report the tool streamer separated from its text (chat only uses it)
``tool_start`` / ``tool_args`` / ``tool_call``   the streamer's tool-call stages
``tool_end``   close a rejected partial call with exactly what was already sent
``text`` / ``tool_*`` events from the end-of-stream flush carry ``flushed=True``.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from typing import Any

from yunshu_engine.request_tracker import current_request_info
from yunshu_engine.tool_format import AMBIGUOUS, UNDECLARED, output_was_cut

from ..x_yunshu import note_round
from .errors import engine_refusal
from .events import MAX_TEXT_BUFFER, TRUNCATE_KEEP, Event, OutputState

logger = logging.getLogger(__name__)


class OutputEvents:
    """Async iterator of :class:`Event` over an engine output stream.

    ``tool_streamer``  routes visible text through a ToolCallStreamer.
    ``want_logprobs``  with a tool streamer, a target report is split off as its own event.
    ``keep_all_text``  keep the whole visible text (final json_schema validation needs it).
    ``drop_tool_calls``  tool_choice "none": the streamer strips call markup but no call event is emitted.
    ``on_error``       maps an engine error string to the exception to raise (a memory
                   refusal keeps its type, so every dialect words it right).
    """

    def __init__(
        self,
        stream: AsyncIterator,
        *,
        tool_streamer: Any = None,
        want_logprobs: bool = False,
        keep_all_text: bool = False,
        on_error: Callable[[str], Exception] = engine_refusal,
        on_output: Callable[[OutputState], None] | None = None,
        drop_tool_calls: bool = False,
        charge_prompt: bool = True,
        require_tool_call: bool = False,
    ):
        self._drop_tools = drop_tool_calls
        self._require_tool_call = require_tool_call
        self._showed_text = False
        self._charge_prompt = charge_prompt
        self._stream = stream
        self._streamer = tool_streamer
        self._want_lp = want_logprobs
        self._keep_all = keep_all_text
        self._on_error = on_error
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
        text = out.new_text or ""
        if out.completion_tokens:
            s.completion_tokens = max(s.completion_tokens, out.completion_tokens)
        elif text and not reasoning:
            s.completion_tokens += 1
        if getattr(out, "matched_stop", None):
            s.matched_stop = out.matched_stop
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
        note_round(s, charge_prompt=self._charge_prompt)
        async for out in self._stream:
            if getattr(out, "error", None):
                err = str(out.error)
                raise self._on_error(err)
            reasoning = self._fold(out)
            text = out.new_text or ""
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
            cut = output_was_cut(s.finish_reason, s.matched_stop)
            tail = self._streamer.flush(cut=cut)
            for so in tail:
                for ev in self._tool_event(so, flushed=True):
                    yield ev
            self._mark_undelivered(s, cut)
        if (info := current_request_info.get()) is not None:
            info.ending = s.ending  # type: ignore[attr-defined]  # the logs report it

    def _mark_undelivered(self, s: OutputState, cut: bool) -> None:
        """Only required calls fail on unreadable output; ordinary calls recover as text.

        Real engine cuts retain their limit ending and undelivered-call telemetry.
        """
        streamer = self._streamer
        why = list(streamer.not_delivered)
        delivered = streamer.delivered_call and not self._drop_tools
        if self._drop_tools and streamer.delivered_call:
            why.append("tool_choice")
        if (
            not cut
            and self._require_tool_call
            and not self._drop_tools
            and (streamer.broken_call or streamer.lost_call)
        ):
            from ..error_envelope import EngineStreamError

            # The client required a call. Keep the structured error without putting
            # model output (which can contain private files) in errors or logs.
            raise EngineStreamError(
                f"Model output could not be read as a tool call "
                f"(family={streamer.family}, length={len(s.text)})",
                code="server_error",
            )
        if not why:
            return
        info = current_request_info.get()
        if info is not None:
            info.tool_calls_not_delivered = why  # type: ignore[attr-defined]
        empty = not delivered and not self._showed_text
        lost = streamer.lost_call and not self._drop_tools and (cut or not delivered)
        # a call the request's own limits filtered is not a cut one: the model stopped by itself
        cut_or_unknown = set(why) & {"unreadable_or_cut", AMBIGUOUS, UNDECLARED}
        if cut and (lost or empty) and cut_or_unknown and not s.matched_stop:
            s.call_cut = True
            logger.warning(
                "tool call not delivered (%s); the reply reports it was not complete",
                ", ".join(why),
            )

    def _visible(self, out: Any, text: str, lp: Any, final: bool):
        s = self.state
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
        yield Event("text", text, lp, final, raw=text, output=out)

    def _tool_event(self, so, *, flushed=False, raw="", final=False, out=None):
        if so.text:
            text = so.text
            self._showed_text = self._showed_text or bool(text.strip())
            yield Event(
                "text", text, None, final, flushed, True, raw=so.text, output=out
            )
        elif self._drop_tools and (
            getattr(so, "tool_call_start", None)
            or getattr(so, "tool_call_args_delta", None)
            or getattr(so, "tool_call", None)
        ):
            return
        elif getattr(so, "tool_call_end", None):
            yield Event("tool_end", tool=so.tool_call_end, flushed=flushed)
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
