"""Incremental tool-call extraction for streamed model output.

Feeds text chunks through the model's tool-call formats (``tool_format``):
text outside calls streams out as soon as it cannot be the start of a call
marker; from a start marker on, text is held until the format's end marker,
then the call is parsed and emitted as a start (id + name) followed by the
complete call. A span no format can read is released as text. Tool markup
never reaches the content stream, and every call is keyed by a start before
its arguments.

Request constraints apply at the source: a named ``tool_choice`` drops calls
to other functions, ``parallel_tool_calls=False`` keeps only the first call,
and arguments are typed with the request's tool schemas.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any

from yunshu_engine.arch import formats as format_table

from .tool_arguments import coerce_tool_arguments, tool_schemas
from .tool_format import (
    AMBIGUOUS,
    HARMONY,
    KIMI,
    MISTRAL,
    UNDECLARED,
    ToolFormat,
    cut_whole_message,
    fallback_formats,
    next_start,
    openai_tools,
    parse_block,
    record_tool_outcome,
    whole_calls,
)
from .tool_partial import RAW_JSON_FORMATS, partial_arguments


class StreamState(Enum):
    TEXT = auto()  # streaming content
    TOOL_CALL = auto()  # inside a call span, holding text
    WHOLE = auto()  # the message may itself be a JSON call


@dataclass
class ToolCallResult:
    id: str
    name: str
    arguments: str  # JSON object string


@dataclass
class StreamOutput:
    """One output: ``text`` to emit as content, a ``tool_call_start`` (id +
    name), a ``tool_call_args_delta``, or a complete ``tool_call``."""

    text: str = ""
    tool_call: ToolCallResult | None = None
    state: StreamState = StreamState.TEXT
    tool_call_start: ToolCallResult | None = None
    tool_call_args_delta: str = ""


class ToolCallStreamer:
    def __init__(
        self,
        formats: Sequence[ToolFormat] | None = None,
        *,
        forced_tool_name: str | None = None,
        allow_parallel: bool = True,
        max_calls: int | None = None,
        tools: Any = None,
        call_id_prefix: str = "call_",
        incremental: bool = False,
    ) -> None:
        # send a call's name and arguments while it is still being written (streaming routes)
        self._incremental = incremental
        self._formats = tuple(formats) if formats else fallback_formats()
        self._starts = tuple(f.start for f in self._formats if f.start and not f.whole)
        # First character of every start marker: a delta holding none of them
        # cannot open, split or hold back a marker, so the TEXT-state scan is a
        # provable no-op for it (omlx 5c9bf2e1: 23.5 us -> 0.70 us per prose
        # delta on their filter). Derived from the registered formats, so a new
        # dialect extends it automatically.
        self._marker_triggers = frozenset(start[0] for start in self._starts)
        self._whole = any(f.whole for f in self._formats)
        self._whole_prefixes = tuple(
            dict.fromkeys(p for f in self._formats if f.whole for p in f.whole_prefixes)
        )
        self._tools = openai_tools(tools)
        prefix_names = format_table.table("tool_call_names")["prefix_call_names"]
        if any(f.whole and f.name in prefix_names for f in self._formats):
            self._whole_prefixes += tuple(
                t["function"]["name"] + "(" for t in self._tools or []
            )
        self._schemas = tool_schemas(tools)
        self._forced = forced_tool_name
        self._allow_parallel = allow_parallel
        self._max_calls = max_calls
        self._prefix = call_id_prefix
        self.reset()

    def reset(self) -> None:
        self._buf = ""
        # where the open call's end-marker scan resumes (see tool_format._span_end)
        self._span_memo: dict = {}
        self._state = StreamState.WHOLE if self._whole else StreamState.TEXT
        self._counter = 0
        self._accepted = 0
        self._failed_blocks = 0
        self._cut = False
        # calls dropped because the output ended inside them
        self._lost: list[str] = []
        # the call whose pieces are going out: [id, name, arguments sent so far]
        self._live: list[str] | None = None
        self._seen = 0
        # pieces went out of a call that was then not delivered: its JSON stays open
        self._broken = False
        self._filtered: list[str] = []
        # calls of a format with raw values, held until what follows shows they were whole
        self._held: list[dict] = []
        self._held_close = ""
        self._after = ""
        # text other than whitespace (or the next call) followed a held call
        self._trailing = ""
        # an ambiguous call was dropped: the rest of the reply is not read
        self._dead = False
        # an open call whose end is the end of its JSON value (Mistral)
        self._json_open = False

    @property
    def state(self) -> StreamState:
        return self._state

    # ── public API ──

    def process_token(self, token: str) -> list[StreamOutput]:
        if not token or self._dead:
            return []
        if (
            self._state is StreamState.TEXT
            and not self._buf
            and not self._json_open
            and not self._held
            and self._marker_triggers.isdisjoint(token)
        ):
            # Prose fast path: no marker can begin, split or hold back, so the
            # scan is a provable no-op — emit the delta as content. Equivalence:
            # in TEXT state with an empty buffer, next_start finds no start and
            # _partial_marker_len keeps nothing (every marker prefix begins with
            # a trigger character the token lacks), so the slow path emits
            # exactly this token and leaves the state unchanged.
            return [StreamOutput(text=token)]
        self._buf += token
        if self._json_open and "}" not in token and "]" not in token:
            # a JSON-ended call cannot complete without a closing bracket: no re-parse
            out: list[StreamOutput] = []
            if self._incremental and (found := next_start(self._buf, self._formats)):
                self._progress(found[2], out)
            return out
        return self._drain(final=False)

    @property
    def lost_call(self) -> bool:
        """An unfinished call was dropped at the end of the output."""
        return any(entry != UNDECLARED for entry in self._lost)

    @property
    def broken_call(self) -> bool:
        """A call was partly sent and will never be completed."""
        return self._broken

    @property
    def not_delivered(self) -> list[str]:
        """Why a call the model wrote never reached the client, one word each (empty: every call
        did): dropped as cut or unreadable, or filtered by the request's own limits."""
        why = [
            entry if entry in (AMBIGUOUS, UNDECLARED) else "unreadable_or_cut"
            for entry in self._lost
        ]
        return sorted({*why, *self._filtered})

    @property
    def delivered_call(self) -> bool:
        """At least one complete call went out."""
        return self._accepted > 0

    def flush(self, *, cut: bool = False) -> list[StreamOutput]:
        """The end of the output. ``cut``: it stopped short of the model's own stop, so an open
        call is dropped, never repaired (:func:`tool_format.output_was_cut`)."""
        self._cut = cut
        out = self._drain(final=True)
        rest = self._trailing.strip()
        if (
            cut
            and self._held
            and rest
            and not any(s.startswith(rest) or rest.startswith(s) for s in self._starts)
        ):
            # cut by a limit with text after the call: its end may be a line of the value
            self._held = []
            self._lost.append(AMBIGUOUS)
            self._failed_blocks += 1
        self._release(out)
        self._abandon()
        record_tool_outcome(self._accepted, self._failed_blocks)
        return out

    # ── internals ──

    def _drain(self, final: bool) -> list[StreamOutput]:
        out: list[StreamOutput] = []
        if self._state is StreamState.WHOLE:
            head = self._buf.lstrip()
            if not final and any(p.startswith(head) for p in self._whole_prefixes):
                return out  # nothing yet, or a partial python tag
            if head.startswith(self._whole_prefixes) and not final:
                return out  # the message may be a JSON call: hold it
            if head.startswith(self._whole_prefixes):
                calls = whole_calls(
                    self._buf, self._formats, self._tools, cut=self._cut
                )
                if calls is None and self._cut:
                    if cut_whole_message(self._buf, self._tools):
                        self._lost.append("whole")
                        self._failed_blocks += 1
                        calls = []
                if calls is not None:
                    self._buf = ""
                    self._span_memo.clear()
                    for call in calls:
                        self._emit_call(call, out)
                    return out
            self._state = StreamState.TEXT
        while self._buf:
            found = next_start(self._buf, self._formats)
            if found is None:
                keep = 0 if final else self._partial_marker_len()
                text = self._buf[: len(self._buf) - keep]
                if text:
                    self._watch(text)
                    out.append(StreamOutput(text=text))
                self._buf = self._buf[len(self._buf) - keep :]
                self._span_memo.clear()
                self._state = StreamState.TEXT
                break
            at, _marker, group = found
            if at:
                self._watch(self._buf[:at])
                out.append(StreamOutput(text=self._buf[:at]))
                self._buf = self._buf[at:]
                self._span_memo.clear()
            self._state = StreamState.TOOL_CALL
            parsed = parse_block(
                self._buf,
                0,
                group,
                self._tools,
                final=final,
                memo=self._span_memo,
                cut=self._cut,
                lost=self._lost,
            )
            self._json_open = parsed is None and all(
                f.span.json_end and not f.end for f in group
            )
            if parsed is None:
                if self._incremental and not final:
                    self._progress(group, out)
                break  # end marker not here yet
            calls, end, dropped = parsed
            if not calls:
                self._failed_blocks += 1
                if not self._held:
                    self._abandon()
            if AMBIGUOUS in self._lost:
                self._dead, self._buf = True, ""
                self._span_memo.clear()
                break
            grammar = group[0].span.values
            if calls and grammar:
                # a call with text behind it stays held: a cut reply must not deliver it
                if not self._trailing.strip():
                    self._release(out)
                self._held = [*self._held, *calls]
                self._held_close, self._after = grammar.close, ""
            elif calls:
                for call in calls:
                    self._emit_call(call, out)
            elif not dropped:
                # a bare marker behind a held call is what follows that call, as any text is
                self._watch(self._buf[:end])
                out.append(StreamOutput(text=self._buf[:end]))
            self._buf = self._buf[end:]
            self._span_memo.clear()
            self._state = StreamState.TEXT
        return out

    def _abandon(self) -> None:
        if self._live is not None:
            self._broken, self._live = True, None

    def _refusal(self, name: str, accepted: int) -> str | None:
        """Why a call of ``name`` may not be delivered, decided by its name alone."""
        if self._tools and name not in {t["function"]["name"] for t in self._tools}:
            return UNDECLARED
        if self._forced is not None and name != self._forced:
            return "tool_choice"
        if not self._allow_parallel and accepted >= 1:
            return "parallel_tool_calls"
        if self._max_calls is not None and accepted >= self._max_calls:
            return "max_tool_calls"
        return None

    def _types(self, name: str) -> dict:
        schema = (self._schemas or {}).get(name) or {}
        return {
            key: prop.get("type")
            for key, prop in (schema.get("properties") or {}).items()
            if isinstance(prop, dict)
        }

    def _progress(self, group, out: list[StreamOutput]) -> None:
        """Send what can no longer change of the open call: its name, then more arguments."""
        if self._held or not self._tools:
            return  # an earlier call still waits: calls go out in order
        body = self._buf[len(group[0].start) :]
        # a very long call is looked at less often: each look reads all of it
        if self._live is not None and 0 <= len(body) - self._seen < len(body) // 1024:
            return
        self._seen = len(body)
        seen = None
        for fmt in group:
            # an upstream reader of the same name rewrites the JSON: it sends the call whole
            if fmt.name in RAW_JSON_FORMATS and fmt not in (KIMI, MISTRAL, HARMONY):
                continue
            seen = partial_arguments(fmt.name, body, self._types)
            if seen is not None:
                break
        if seen is None:
            return
        name, prefix = seen
        if self._live is None:
            if self._refusal(name, self._accepted) is not None:
                return  # filtered when the whole call is read, with its reason
            call_id = f"{self._prefix}{self._counter:x}"
            self._counter += 1
            self._live = [call_id, name, ""]
            out.append(
                StreamOutput(
                    tool_call_start=ToolCallResult(id=call_id, name=name, arguments=""),
                    state=StreamState.TOOL_CALL,
                )
            )
        _id, live_name, sent = self._live
        if name == live_name and len(prefix) > len(sent) and prefix.startswith(sent):
            self._live[2] = prefix
            out.append(
                StreamOutput(
                    tool_call_args_delta=prefix[len(sent) :],
                    state=StreamState.TOOL_CALL,
                )
            )

    def _release(self, out: list[StreamOutput]) -> None:
        held, self._held = self._held, []
        self._trailing = ""
        for call in held:
            self._emit_call(call, out)

    def _watch(self, text: str) -> None:
        """Text after a held call: a value closer in it means the block ended inside the value."""
        if not self._held:
            return
        if len(self._trailing) < 64:
            self._trailing += text if self._trailing or text.strip() else ""
        self._after = self._after[-len(self._held_close) :] + text
        if self._held_close in self._after:
            self._held = []
            self._dead = True
            self._lost.append(AMBIGUOUS)
            self._failed_blocks += 1

    def _partial_marker_len(self) -> int:
        """Length of the longest buffer suffix that could begin a marker."""
        best = 0
        for marker in self._starts:
            for n in range(min(len(marker) - 1, len(self._buf)), best, -1):
                if self._buf.endswith(marker[:n]):
                    best = n
                    break
        return best

    def _emit_call(self, call: dict, out: list[StreamOutput]) -> None:
        name = call["name"]
        refused = self._refusal(name, self._accepted)
        if refused is not None:
            self._filtered.append(refused)
            return
        args = coerce_tool_arguments(name, call["arguments"], self._schemas)
        if self._live is not None and self._live[1] == name:
            call_id, _name, sent = self._live
            self._live = None
            if not args.startswith(sent):
                # what was sent is not how the call ends: never close it
                self._broken = True
                self._lost.append("streamed_prefix")
                return
            self._accepted += 1
            if args[len(sent) :]:
                out.append(
                    StreamOutput(
                        tool_call_args_delta=args[len(sent) :],
                        state=StreamState.TOOL_CALL,
                    )
                )
            out.append(
                StreamOutput(
                    tool_call=ToolCallResult(id=call_id, name=name, arguments=args),
                    state=StreamState.TOOL_CALL,
                )
            )
            return
        self._abandon()
        self._accepted += 1
        call_id = f"{self._prefix}{self._counter:x}"
        self._counter += 1
        out.append(
            StreamOutput(
                tool_call_start=ToolCallResult(id=call_id, name=name, arguments=""),
                state=StreamState.TOOL_CALL,
            )
        )
        out.append(
            StreamOutput(
                tool_call=ToolCallResult(id=call_id, name=name, arguments=args),
                state=StreamState.TOOL_CALL,
            )
        )
