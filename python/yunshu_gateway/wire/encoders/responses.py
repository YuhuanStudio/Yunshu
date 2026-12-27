"""Canonical Responses events -> ``response.*`` stream events: the event builders (dicts) and their SSE frames.

``responses_<name>_event`` builds one event as a dict (what a loop can rewrite before it is serialized);
``format_responses_<name>`` is the same event as an SSE frame.
"""

from __future__ import annotations

import contextvars
import json
import time
from types import SimpleNamespace
from typing import Any, cast

from ...usage_shapes import responses_usage
from ...x_yunshu import stamp_event

# ── OpenAI Responses API SSE Formatters ──

# The Responses API uses its own SSE event types (response.created,
# response.output_text.delta, response.completed, etc.) distinct from
# Chat Completions.  Each SSE line uses the form:
# event: <event_type>\ndata: <json>\n\n
# The JSON payload carries a `type` field matching the event type plus
# event-specific fields defined in the openai.types.responses package.


# The request's echoed configuration (instructions, temperature, tools, truncation, ...):
# set by the Responses route so every response.* event carries the same fields the
# final Response object has, as OpenAI's do.
RESPONSES_ECHO: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "yunshu_responses_echo", default=None
)


def _responses_base_response(
    response_id: str,
    model: str,
    status: str = "in_progress",
    created_at: float | None = None,
    output: list | None = None,
    usage: dict | None = None,
) -> dict:
    """Build a minimal Response object for Responses API events."""
    resp: dict[str, Any] = {
        "id": response_id,
        "object": "response",
        "created_at": created_at if created_at is not None else int(time.time()),
        "model": model,
        "status": status,
        "output": output or [],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }
    echo = RESPONSES_ECHO.get()
    if echo:
        resp.update(echo)
    if usage is not None:
        resp["usage"] = usage
    return resp


def responses_created_event(
    response_id: str,
    model: str,
    seq: int = 0,
) -> dict:
    """response.created — initial event with empty response object."""
    data = {
        "type": "response.created",
        "response": _responses_base_response(response_id, model, status="in_progress"),
        "sequence_number": seq,
    }
    return data


def responses_in_progress_event(
    response_id: str,
    model: str,
    seq: int = 1,
) -> dict:
    """response.in_progress — response processing started."""
    data = {
        "type": "response.in_progress",
        "response": _responses_base_response(response_id, model, status="in_progress"),
        "sequence_number": seq,
    }
    return data


def responses_output_item_added_event(
    response_id: str,
    model: str,
    item_id: str,
    output_index: int = 0,
    seq: int = 2,
    item_type: str = "message",
    call_id: str | None = None,
    name: str | None = None,
    arguments: str = "",
) -> dict:
    """response.output_item.added — new output item (message or function_call) added."""
    if item_type == "message":
        item = {
            "type": "message",
            "id": item_id,
            "role": "assistant",
            "content": [],
            "status": "in_progress",
        }
    elif item_type == "function_call":
        # the OpenAI Responses spec requires the function_call item on
        # output_item.added to carry call_id/name/arguments (a strict client reads name/
        # call_id off the `added` event). The old generic branch emitted only {type,id,
        # status}, so those were missing until the later .done event.
        item = {
            "type": "function_call",
            "id": item_id,
            "call_id": call_id or "",
            "name": name or "",
            "arguments": arguments,
            "status": "in_progress",
        }
    else:
        # Generic item — caller will fill details via done event
        item = {
            "type": item_type,
            "id": item_id,
            "status": "in_progress",
        }
        if item_type == "reasoning":
            item["summary"] = []  # required by the SDK's ResponseReasoningItem
    data = {
        "type": "response.output_item.added",
        "output_index": output_index,
        "item": item,
        "sequence_number": seq,
    }
    return data


def responses_content_part_added_event(
    item_id: str,
    output_index: int = 0,
    content_index: int = 0,
    seq: int = 3,
) -> dict:
    """response.content_part.added — content part added to output item."""
    part = {
        "type": "output_text",
        "text": "",
        "annotations": [],
    }
    data = {
        "type": "response.content_part.added",
        "output_index": output_index,
        "content_index": content_index,
        "item_id": item_id,
        "part": part,
        "sequence_number": seq,
    }
    return data


def responses_text_delta_event(
    delta: str,
    item_id: str,
    output_index: int = 0,
    content_index: int = 0,
    logprobs: list | None = None,
    seq: int = 4,
) -> dict:
    """response.output_text.delta — text content delta."""
    data: dict[str, Any] = {
        "type": "response.output_text.delta",
        "output_index": output_index,
        "content_index": content_index,
        "item_id": item_id,
        "delta": delta,
        "logprobs": logprobs or [],
        "sequence_number": seq,
    }
    return data


def responses_text_done_event(
    text: str,
    item_id: str,
    output_index: int = 0,
    content_index: int = 0,
    logprobs: list | None = None,
    seq: int = 0,
) -> dict:
    """response.output_text.done — text content completed."""
    data: dict[str, Any] = {
        "type": "response.output_text.done",
        "output_index": output_index,
        "content_index": content_index,
        "item_id": item_id,
        "text": text,
        "logprobs": logprobs or [],
        "sequence_number": seq,
    }
    return data


def responses_content_part_done_event(
    item_id: str,
    text: str = "",
    output_index: int = 0,
    content_index: int = 0,
    seq: int = 0,
) -> dict:
    """response.content_part.done — content part completed."""
    part = {
        "type": "output_text",
        "text": text,
        "annotations": [],
    }
    data = {
        "type": "response.content_part.done",
        "output_index": output_index,
        "content_index": content_index,
        "item_id": item_id,
        "part": part,
        "sequence_number": seq,
    }
    return data


def responses_output_item_done_event(
    item_id: str,
    text: str = "",
    output_index: int = 0,
    seq: int = 0,
) -> dict:
    """response.output_item.done — output item completed."""
    item: dict[str, Any] = {
        "type": "message",
        "id": item_id,
        "role": "assistant",
        "content": [
            {
                "type": "output_text",
                "text": text,
                "annotations": [],
            }
        ],
        "status": "completed",
    }
    data = {
        "type": "response.output_item.done",
        "output_index": output_index,
        "item": item,
        "sequence_number": seq,
    }
    return data


def responses_completed_event(
    response_id: str,
    model: str,
    output: list,
    input_tokens: int = 0,
    output_tokens: int = 0,
    total_tokens: int = 0,
    reasoning_tokens: int = 0,
    cached_tokens: int = 0,
    seq: int = 0,
) -> dict:
    """response.completed — final event with full response and usage."""
    usage: dict[str, Any] = responses_usage(
        input_tokens, output_tokens, reasoning_tokens, cached_tokens
    )
    usage["total_tokens"] = total_tokens or usage["total_tokens"]
    completed_at = int(time.time())
    resp = _responses_base_response(
        response_id,
        model,
        status="completed",
        output=output,
        usage=usage,
    )
    resp["completed_at"] = completed_at
    data = {
        "type": "response.completed",
        "response": resp,
        "sequence_number": seq,
    }
    return data


def responses_failed_event(
    response_id: str,
    model: str,
    error_code: str = "server_error",
    error_message: str = "An internal error occurred",
    input_tokens: int = 0,
    output_tokens: int = 0,
    total_tokens: int = 0,
    reasoning_tokens: int = 0,
    seq: int = 0,
) -> dict:
    """response.failed — terminal event when generation encounters an error."""
    failed_at = int(time.time())
    resp = _responses_base_response(response_id, model, status="failed")
    resp["failed_at"] = failed_at
    resp["error"] = {"code": error_code, "message": error_message}
    if input_tokens > 0 or output_tokens > 0:
        usage: dict[str, Any] = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
        }
        if reasoning_tokens > 0:
            usage["output_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
        resp["usage"] = usage
    data = {
        "type": "response.failed",
        "response": resp,
        "sequence_number": seq,
    }
    return data


def responses_incomplete_event(
    response_id: str,
    model: str,
    reason: str = "max_output_tokens",
    output: list | None = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    total_tokens: int = 0,
    seq: int = 0,
    reasoning_tokens: int = 0,
    cached_tokens: int = 0,
) -> dict:
    """response.incomplete — terminal event when generation is interrupted."""
    usage: dict[str, Any] = responses_usage(
        input_tokens, output_tokens, reasoning_tokens, cached_tokens
    )
    usage["total_tokens"] = total_tokens or usage["total_tokens"]
    incomplete_at = int(time.time())
    resp = _responses_base_response(
        response_id,
        model,
        status="incomplete",
        output=output or [],
        usage=usage,
    )
    resp["incomplete_at"] = incomplete_at
    resp["incomplete_details"] = {"reason": reason}
    data = {
        "type": "response.incomplete",
        "response": resp,
        "sequence_number": seq,
    }
    return data


def sse(event: dict) -> str:
    """One Responses stream event as an SSE frame (ensure_ascii off, as every response.* event is sent)."""
    stamp_event(event)
    return f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"


def format_responses_created(*args, **kwargs) -> str:
    return sse(responses_created_event(*args, **kwargs))


def format_responses_in_progress(*args, **kwargs) -> str:
    return sse(responses_in_progress_event(*args, **kwargs))


def format_responses_output_item_added(*args, **kwargs) -> str:
    return sse(responses_output_item_added_event(*args, **kwargs))


def format_responses_content_part_added(*args, **kwargs) -> str:
    return sse(responses_content_part_added_event(*args, **kwargs))


def format_responses_text_delta(*args, **kwargs) -> str:
    return sse(responses_text_delta_event(*args, **kwargs))


def format_responses_text_done(*args, **kwargs) -> str:
    return sse(responses_text_done_event(*args, **kwargs))


def format_responses_content_part_done(*args, **kwargs) -> str:
    return sse(responses_content_part_done_event(*args, **kwargs))


def format_responses_output_item_done(*args, **kwargs) -> str:
    return sse(responses_output_item_done_event(*args, **kwargs))


def format_responses_completed(*args, **kwargs) -> str:
    return sse(responses_completed_event(*args, **kwargs))


def format_responses_failed(*args, **kwargs) -> str:
    return sse(responses_failed_event(*args, **kwargs))


def format_responses_incomplete(*args, **kwargs) -> str:
    return sse(responses_incomplete_event(*args, **kwargs))


# ── the stream encoder ───────────────────────────────────────────────────────

# an engine-side stop the client did not ask for is a failure (a client cancel is the ``_cancelled`` branch);
# ``incomplete`` carries only the spec reasons (``max_output_tokens``, ``content_filter``)


def _ascii_only(event: dict) -> bool:
    """Reasoning summary events were always sent with ``ensure_ascii`` on; every other event with it off."""
    kind = event["type"]
    return cast(
        bool,
        kind.startswith("response.reasoning_summary")
        or (
            kind == "response.output_item.done"
            and event.get("item", {}).get("type") == "reasoning"
        ),
    )


def to_sse(event: dict) -> str:
    """One stream event dict as an SSE frame, byte-equal to what the route always sent."""
    if _ascii_only(event):
        stamp_event(event)
        return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
    return sse(event)


class ResponsesEncoder:
    """Stateful encoder of one streamed Responses object: ``start`` / ``feed`` / ``finish`` / ``abort``
    return event dicts (serialize each with ``to_sse``).

    ``resolve_calls(text, finish_reason, matched_stop) -> (tool_calls | None, clean_text)`` is the route's tool-call
    extraction (it may raise to fail the response); ``format_logprobs(event) -> list | None`` shapes a
    text event's logprobs; ``seal(text) -> dict`` is the reasoning item's ``encrypted_content`` extra;
    ``cancelled() -> bool`` and ``truncated`` (finish reasons that mean ``max_output_tokens``) decide
    the terminal event.
    """

    def __init__(
        self,
        *,
        response_id: str,
        model: str,
        resolve_calls,
        format_logprobs,
        seal,
        cancelled,
    ):
        import uuid

        self._uuid = uuid
        self.response_id = response_id
        self.model = model
        self._resolve = resolve_calls
        self._lp = format_logprobs
        self._seal = seal
        self._cancelled = cancelled
        self.msg_id = f"msg-{uuid.uuid4().hex[:24]}"
        self.rs_id = f"rs-{uuid.uuid4().hex[:24]}"
        self._seq = 0
        self._started = False
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.cached_tokens = 0
        self.text = ""
        self.thinking = ""
        self.item_added = False
        self.content_added = False
        self.reasoning_added = False
        self.reasoning_done = False
        self.msg_index = 0
        self.rs_index = 0
        # messages already ended (a call followed them), by output_index; the open one's text
        self._ended: dict[int, dict] = {}
        self._msg_text: list[str] = []
        self._next_index = 0
        # function_call items by output_index, and the one still being written
        self._calls: dict[int, dict] = {}
        self._live_call: tuple[str, int] | None = None
        self._lead_ws: list[str] = []
        # filled by finish()
        self.terminal_status = ""
        self.final_output: list = []

    def next_seq(self) -> int:
        self._seq += 1
        return self._seq

    # ---- lifecycle ------------------------------------------------------------
    def start(self) -> list[dict]:
        self._started = True
        return [
            responses_created_event(self.response_id, self.model, seq=self.next_seq()),
            responses_in_progress_event(
                self.response_id, self.model, seq=self.next_seq()
            ),
        ]

    def keepalive(self) -> dict:
        return responses_in_progress_event(
            self.response_id, self.model, seq=self.next_seq()
        )

    def sync(self, st) -> None:
        counts = st.counts()
        self.prompt_tokens = counts.prompt or self.prompt_tokens
        self.completion_tokens = counts.completion
        self.reasoning_tokens = counts.reasoning or self.reasoning_tokens
        self.cached_tokens = counts.cached
        self.text = st.text
        self.thinking = st.thinking

    # ---- items ------------------------------------------------------------------
    def _ensure_reasoning_item(self) -> list[dict]:
        if self.reasoning_added:
            return []
        self.reasoning_added = True
        self.rs_index = self._take_index()
        return [
            responses_output_item_added_event(
                self.response_id,
                self.model,
                item_id=self.rs_id,
                output_index=self.rs_index,
                seq=self.next_seq(),
                item_type="reasoning",
            ),
            {
                "type": "response.reasoning_summary_part.added",
                "item_id": self.rs_id,
                "output_index": self.rs_index,
                "summary_index": 0,
                "part": {"type": "summary_text", "text": ""},
                "sequence_number": self.next_seq(),
            },
        ]

    def _reasoning_item(self) -> dict:
        return {
            "type": "reasoning",
            "id": self.rs_id,
            "summary": [{"type": "summary_text", "text": self.thinking}],
            **self._seal(self.thinking),
            "status": "completed",
        }

    def _close_reasoning(self) -> list[dict]:
        if self.reasoning_done or not self.reasoning_added:
            return []
        self.reasoning_done = True
        return [
            {
                "type": "response.reasoning_summary_text.done",
                "item_id": self.rs_id,
                "output_index": self.rs_index,
                "summary_index": 0,
                "text": self.thinking,
                "sequence_number": self.next_seq(),
            },
            {
                "type": "response.reasoning_summary_part.done",
                "item_id": self.rs_id,
                "output_index": self.rs_index,
                "summary_index": 0,
                "part": {"type": "summary_text", "text": self.thinking},
                "sequence_number": self.next_seq(),
            },
            {
                "type": "response.output_item.done",
                "output_index": self.rs_index,
                "item": self._reasoning_item(),
                "sequence_number": self.next_seq(),
            },
        ]

    def _ensure_msg_item(self) -> list[dict]:
        if self.item_added:
            return []
        self.msg_index = self._take_index()
        self.item_added = True
        out = [
            responses_output_item_added_event(
                self.response_id,
                self.model,
                item_id=self.msg_id,
                output_index=self.msg_index,
                seq=self.next_seq(),
            ),
            responses_content_part_added_event(
                item_id=self.msg_id,
                output_index=self.msg_index,
                content_index=0,
                seq=self.next_seq(),
            ),
        ]
        self.content_added = True
        return out

    # ---- function calls, sent while the model writes them ---------------------
    def _take_index(self) -> int:
        self._next_index += 1
        return self._next_index - 1

    def _open_call(self, tool) -> list[dict]:
        call = {
            "type": "function_call",
            "id": f"fc-{self._uuid.uuid4().hex[:24]}",
            "call_id": f"call_{self._uuid.uuid4().hex[:8]}",
            "name": tool.name,
            "arguments": "",
            "status": "incomplete",  # until it is whole
        }
        before = self._close_reasoning() + self._end_message()
        self._lead_ws.clear()
        index = self._take_index()
        self._calls[index] = call
        self._live_call = (tool.id, index)
        return before + [
            responses_output_item_added_event(
                self.response_id,
                self.model,
                item_id=call["id"],
                output_index=index,
                seq=self.next_seq(),
                item_type="function_call",
                call_id=call["call_id"],
                name=call["name"],
            )
        ]

    def _call_delta(self, delta: str) -> list[dict]:
        if self._live_call is None or not delta:
            return []
        index = self._live_call[1]
        call = self._calls[index]
        call["arguments"] += delta
        return [
            {
                "type": "response.function_call_arguments.delta",
                "item_id": call["id"],
                "output_index": index,
                "delta": delta,
                "sequence_number": self.next_seq(),
            }
        ]

    def _close_call(self, tool) -> list[dict]:
        out: list[dict] = []
        if self._live_call is None or self._live_call[0] != tool.id:
            out.extend(self._open_call(tool))
        assert self._live_call is not None
        index = self._live_call[1]
        call = self._calls[index]
        out.extend(self._call_delta((tool.arguments or "")[len(call["arguments"]) :]))
        self._live_call = None
        call["status"] = "completed"
        out.append(
            {
                "type": "response.function_call_arguments.done",
                "item_id": call["id"],
                "output_index": index,
                "call_id": call["call_id"],
                "name": call["name"],
                "arguments": call["arguments"],
                "sequence_number": self.next_seq(),
            }
        )
        out.append(
            {
                "type": "response.output_item.done",
                "output_index": index,
                "item": dict(call),
                "sequence_number": self.next_seq(),
            }
        )
        return out

    def _abandon_call(self) -> list[dict]:
        """Close an unreadable call with exactly the arguments already sent."""
        if self._live_call is None:
            return []
        index = self._live_call[1]
        call = self._calls[index]
        self._live_call = None
        return [
            {
                "type": "response.function_call_arguments.done",
                "item_id": call["id"],
                "output_index": index,
                "arguments": call["arguments"],
                "call_id": call["call_id"],
                "name": call["name"],
                "sequence_number": self.next_seq(),
            },
            {
                "type": "response.output_item.done",
                "output_index": index,
                "item": dict(call),
                "sequence_number": self.next_seq(),
            },
        ]

    def _end_message(self) -> list[dict]:
        """End the open message before the item that follows it: clients record items in the
        order they end."""
        if not self.item_added:
            return []
        text = "".join(self._msg_text)
        out = [
            responses_text_done_event(
                text=text,
                item_id=self.msg_id,
                content_index=0,
                seq=self.next_seq(),
                output_index=self.msg_index,
            ),
            responses_content_part_done_event(
                item_id=self.msg_id,
                text=text,
                content_index=0,
                seq=self.next_seq(),
                output_index=self.msg_index,
            ),
            responses_output_item_done_event(
                item_id=self.msg_id,
                text=text,
                seq=self.next_seq(),
                output_index=self.msg_index,
            ),
        ]
        self._ended[self.msg_index] = self._message_item(text)
        self.item_added = self.content_added = False
        self.msg_id = f"msg-{self._uuid.uuid4().hex[:24]}"
        self._msg_text = []
        return out

    def _message_item(self, text: str) -> dict:
        return {
            "type": "message",
            "id": self.msg_id,
            "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
            "status": "completed",
        }

    def _text_delta(self, delta: str, logprobs) -> dict:
        self._msg_text.append(delta)
        return responses_text_delta_event(
            delta=delta,
            item_id=self.msg_id,
            output_index=self.msg_index,
            content_index=0,
            logprobs=logprobs,
            seq=self.next_seq(),
        )

    def _emit_reasoning(self, text: str) -> list[dict]:
        if not text:
            return []
        out = self._ensure_reasoning_item()
        out.append(
            {
                "type": "response.reasoning_summary_text.delta",
                "item_id": self.rs_id,
                "output_index": 0,
                "summary_index": 0,
                "delta": text,
                "sequence_number": self.next_seq(),
            }
        )
        return out

    def _emit_text(self, text: str, lp, *, streamed: bool) -> list[dict]:
        """A visible-text delta. A streamed piece (released by the tool streamer) holds leading whitespace
        back until real text opens the message item, so a reply that is only a call never opens one;
        logprobs are dropped on that path (the text no longer aligns with its token)."""
        if not text:
            return []
        if streamed:
            if not self.item_added and not text.strip():
                self._lead_ws.append(text)
                return []
            out = self._ensure_msg_item()
            out.append(self._text_delta("".join(self._lead_ws) + text, None))
            self._lead_ws.clear()
            return out
        out = self._ensure_msg_item()
        out.append(self._text_delta(text, lp))
        return out

    def feed(self, ev, st) -> list[dict]:
        self.sync(st)
        out: list[dict] = []
        kind = ev.kind
        if kind == "tool_start":
            out.extend(self._open_call(ev.tool))
        elif kind == "tool_args":
            out.extend(self._call_delta(ev.text))
        elif kind == "tool_end":
            out.extend(self._abandon_call())
        elif kind == "tool_call":
            out.extend(self._close_call(ev.tool))
        elif kind == "reasoning":
            out.extend(self._emit_reasoning(ev.text))
        elif kind == "token":
            # visible text closes the reasoning item, even when the streamer holds it
            out.extend(self._close_reasoning())
        elif kind == "text" and ev.flushed:
            # text the streamer held back that turned out to be plain text
            if ev.text:
                out.extend(self._close_reasoning())
                out.extend(self._ensure_msg_item())
                out.append(self._text_delta("".join(self._lead_ws) + ev.text, None))
                self._lead_ws.clear()
        elif kind == "text":
            if not ev.text:
                return out
            out.extend(self._close_reasoning())
            lp = None if ev.via_tool else self._lp(ev)
            out.extend(self._emit_text(ev.text, lp, streamed=ev.via_tool))
        return out

    def _close_message_with(self, text: str) -> list[dict]:
        """The error paths: close the open content part and message item with the text so far."""
        out: list[dict] = []
        if self.content_added:
            out.append(
                responses_content_part_done_event(
                    self.msg_id,
                    text=text,
                    output_index=self.msg_index,
                    content_index=0,
                    seq=self.next_seq(),
                )
            )
        if self.item_added:
            out.append(
                responses_output_item_done_event(
                    self.msg_id,
                    text=text,
                    output_index=self.msg_index,
                    seq=self.next_seq(),
                )
            )
        return out

    def abort(self, error_code: str, error_message: str) -> list[dict]:
        """An error ended the stream: the lifecycle opening if never sent, the open reasoning item and
        message closed, then ``response.failed``."""
        out: list[dict] = []
        if not self._started:
            out.extend(self.start())
        out.extend(self._close_reasoning())
        out.extend(self._close_message_with(self.text))
        if self._live_call is not None:
            index = self._live_call[1]
            out.append(
                {
                    "type": "response.output_item.done",
                    "output_index": index,
                    "item": dict(self._calls[index]),
                    "sequence_number": self.next_seq(),
                }
            )
            self._live_call = None

        out.append(
            responses_failed_event(
                self.response_id,
                self.model,
                error_code=error_code,
                error_message=error_message,
                input_tokens=self.prompt_tokens,
                output_tokens=self.completion_tokens,
                total_tokens=self.prompt_tokens + self.completion_tokens,
                reasoning_tokens=self.reasoning_tokens,
                seq=self.next_seq(),
            )
        )
        return out

    def finish(self, st) -> list[dict]:
        """The end of a completed stream: reasoning item closed, the tool calls resolved, the message and
        function_call items closed, then ``response.completed`` / ``response.incomplete``."""
        self.sync(st)
        last_finish = st.finish_reason
        out = self._close_reasoning()
        tool_calls, clean_text = self._resolve(self.text, last_finish, st.matched_stop)
        # calls seen as they were written are the ones that were delivered
        late = [] if self._calls else tool_calls or []
        tool_calls = [
            c for c in self._calls.values() if c["status"] == "completed"
        ] or (late)
        if (
            self._ended or self._calls
        ):  # the text before the calls is closed; only text after one is left
            drop_msg = True
            out.extend(self._end_message())
        else:
            drop_msg = (
                bool(tool_calls) and not clean_text.strip() and not self.item_added
            )
        if not drop_msg:
            out.extend(self._ensure_msg_item())
            if self._lead_ws:
                out.append(self._text_delta("".join(self._lead_ws), None))
            out.append(
                responses_text_done_event(
                    text=clean_text,
                    item_id=self.msg_id,
                    output_index=self.msg_index,
                    content_index=0,
                    seq=self.next_seq(),
                )
            )
            out.append(
                responses_content_part_done_event(
                    item_id=self.msg_id,
                    text=clean_text,
                    output_index=self.msg_index,
                    content_index=0,
                    seq=self.next_seq(),
                )
            )
            out.append(
                responses_output_item_done_event(
                    item_id=self.msg_id,
                    text=clean_text,
                    output_index=self.msg_index,
                    seq=self.next_seq(),
                )
            )
        items: dict[int, dict] = {}
        if self.thinking:
            items[self.rs_index] = self._reasoning_item()
        items.update(self._ended)
        if not drop_msg:
            items[self.msg_index] = self._message_item(clean_text)
        for tc in late:
            tool = SimpleNamespace(id=None, name=tc["name"], arguments=tc["arguments"])
            out.extend(self._close_call(tool))
        # a call that was never completed is not part of the response: nothing may run it
        items.update(
            {i: c for i, c in self._calls.items() if c["status"] == "completed"}
        )
        final_output = [items[i] for i in sorted(items)]
        self.final_output = final_output
        usage = dict(
            input_tokens=self.prompt_tokens,
            output_tokens=self.completion_tokens,
            total_tokens=self.prompt_tokens + self.completion_tokens,
            reasoning_tokens=self.reasoning_tokens,
            cached_tokens=self.cached_tokens,
        )
        if not self._cancelled() and st.ending == "engine_stopped":
            self.terminal_status = "failed"
            out.append(
                responses_failed_event(
                    self.response_id,
                    self.model,
                    error_code="server_error",
                    error_message=f"generation stopped by the engine (finish_reason={last_finish})",
                    input_tokens=usage["input_tokens"],
                    output_tokens=usage["output_tokens"],
                    total_tokens=usage["total_tokens"],
                    reasoning_tokens=usage["reasoning_tokens"],
                    seq=self.next_seq(),
                )
            )
            return out
        if self._cancelled():
            reason = "cancelled"
        elif st.truncated:  # a cancel's partial call is cut too
            reason = "max_output_tokens"
        elif st.ending == "content_filter":
            reason = "content_filter"
        else:
            reason = ""
        if reason:
            self.terminal_status = "incomplete"
            out.append(
                responses_incomplete_event(
                    response_id=self.response_id,
                    model=self.model,
                    reason=reason,
                    output=final_output,
                    seq=self.next_seq(),
                    **usage,
                )
            )
        else:
            self.terminal_status = "completed"
            out.append(
                responses_completed_event(
                    response_id=self.response_id,
                    model=self.model,
                    output=final_output,
                    seq=self.next_seq(),
                    **usage,
                )
            )
        return out


class ResponsesBody:
    """The non-stream body of one choice: its event stream folded (what an SDK's stream accumulator does).

    ``add`` every event the :class:`ResponsesEncoder` produced for the choice; the terminal
    ``response.completed`` / ``response.incomplete`` payload carries the output items and the status,
    and the text deltas carry the logprobs (a message item holds none)."""

    def __init__(
        self, *, index: int = 0, multi: bool = False, want_logprobs: bool = False
    ):
        self.index = index
        self.multi = multi
        self._want_lp = want_logprobs
        self.output: list[dict] = []
        self.status = "completed"
        self.incomplete_details: dict | None = None
        self.error: dict | None = None
        self.usage: tuple[int, int, int, int] = (0, 0, 0, 0)
        self._lp: list[Any] = []
        self.done = False

    def add(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "response.output_text.delta":
            self._lp.extend(event.get("logprobs") or [])
        elif kind in ("response.completed", "response.incomplete"):
            resp = event["response"]
            self.output = resp.get("output") or []
            self.status = resp.get("status") or self.status
            self.incomplete_details = resp.get("incomplete_details")
            self.done = True
        elif kind == "response.failed":
            resp = event["response"]
            self.status = "failed"
            self.error = resp.get("error")
            self.done = True

    @property
    def reasoning(self) -> str:
        for item in self.output:
            if item.get("type") == "reasoning":
                return "".join(p.get("text", "") for p in item.get("summary") or [])
        return ""

    def items(self) -> list[dict]:
        """The output items; with ``n>1`` the reasoning and message items carry their choice ``index``."""
        out: list[dict] = []
        for item in self.output:
            item = dict(item)
            if item.get("type") == "message":
                if self._want_lp and self._lp:
                    part = dict(item["content"][0])
                    part["logprobs"] = self._lp
                    item["content"] = [part, *item["content"][1:]]
                if self.multi:
                    item["index"] = self.index
            elif item.get("type") == "reasoning" and self.multi:
                item["index"] = self.index
            out.append(item)
        return out


def responses_body(
    *,
    response_id: str,
    model: str,
    echo: dict,
    metadata: Any,
    bodies: list[ResponsesBody],
    status: str,
) -> dict:
    """The non-stream Response object: the folded choices, their usage summed (the prompt counts once)."""
    prompt = max((b.usage[0] for b in bodies), default=0)
    completion = sum(b.usage[1] for b in bodies)
    reasoning = sum(b.usage[2] for b in bodies)
    cached = max((b.usage[3] for b in bodies), default=0)
    now = int(time.time())
    body: dict[str, Any] = {
        "id": response_id,
        "object": "response",
        **echo,
        "created_at": now,
        "completed_at": now,
        "model": model,
        "status": status,
        "output": [item for b in bodies for item in b.items()],
        "metadata": metadata,
        "usage": responses_usage(prompt, completion, reasoning, cached),
    }
    if status == "failed":
        body["error"] = next((b.error for b in bodies if b.error), None)
    if status == "incomplete":
        last = bodies[-1].incomplete_details if bodies else None
        if last:
            body["incomplete_details"] = last
    return body
