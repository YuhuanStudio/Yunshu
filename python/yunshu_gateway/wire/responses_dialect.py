"""Responses API dialect rules that need no router state: forced-tool and tool_choice rules, the
Response object's configuration echo, ``truncation=auto``, ``previous_response_id`` chain replay, stored
input items, the rendered-prompt token count and the finish-reason -> status sets."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from fastapi import HTTPException

from yunshu_engine.context_budget import TemplateRefusalError
from yunshu_engine.output_limits import SOURCE_REQUEST, default_source

from .. import stored_responses
from ..error_envelope import EngineStreamError
from ..memory_refusal import openai_prompt_too_long
from ..reasoning_token import reasoning_text_of, seal_reasoning
from ..server_tools.responses_loop import input_item_to_messages
from ..usage_shapes import responses_usage
from .encoders.responses import (
    ResponsesBody,
    format_responses_completed,
    format_responses_content_part_added,
    format_responses_content_part_done,
    format_responses_created,
    format_responses_failed,
    format_responses_in_progress,
    format_responses_incomplete,
    format_responses_output_item_added,
    format_responses_output_item_done,
    format_responses_text_delta,
    format_responses_text_done,
    to_sse,
)
from .parsers.openai_chat import ChatCompletionRequest
from .parsers.openai_messages import ChatMessage, ToolDefinition, ToolFunction
from .parsers.responses import ResponseInputText, ResponsesRequest
from .parsers.responses_messages import coalesce_assistant_turns
from .request import sampler_extras
from .rounds import Round

if TYPE_CHECKING:
    from yunshu_engine.engine_protocols import GatewayEngine

logger = logging.getLogger(__name__)

_CHAIN_MAX_HOPS = 1000


def forced_by_grammar(req) -> bool:
    """A forced tool_choice (required / one function) that the tool-call grammar enforces."""
    forced = req.tool_choice == "required" or (
        isinstance(req.tool_choice, dict) and bool(req.tool_choice.get("name"))
    )
    return forced


class ForcedCallMissingError(EngineStreamError):
    """A forced tool_choice produced no call: fails the response, never one choice among several."""


def require_forced_call(req, tool_calls, finish_reason) -> None:
    """A forced tool_choice (required / a named function) is a guarantee: a response with no call
    is an error that says so, never an empty message item (the guard of REL item 1)."""
    # a truncated reply answers as `incomplete`, with whatever it had
    if tool_calls or not req.tools or not forced_by_grammar(req):
        return
    if finish_reason in TRUNCATED_FINISH:
        return
    raise ForcedCallMissingError(
        "tool_choice requires a function call but the model produced none "
        f"(finish_reason={finish_reason or 'stop'}); the output was reasoning or text only"
    )


def chat_tool_choice(tool_choice: Any) -> Any:
    """Responses names a forced function flat (``{"type": "function", "name": ...}``); the chat
    tool prompt expects the chat shape, so a named choice becomes a ``ToolChoiceFunction``.
    An ``allowed_tools`` choice keeps only its ``mode``."""
    from ..wire.parsers.openai_messages import ToolChoiceFunction, ToolFunction

    if not isinstance(tool_choice, dict):
        return tool_choice
    if tool_choice.get("name"):
        return ToolChoiceFunction(function=ToolFunction(name=tool_choice["name"]))
    mode = tool_choice.get("mode")
    return mode if isinstance(mode, str) else None


def seal_extra(req, text: str | None) -> dict:
    """``encrypted_content`` for a reasoning item, when the request asked for it (``include``)."""
    if text and "reasoning.encrypted_content" in (getattr(req, "include", None) or []):
        return {"encrypted_content": seal_reasoning(text)}
    return {}


def config_echo(req: ResponsesRequest) -> dict:
    """The request's configuration as the Response object echoes it (OpenAI shape)."""
    reasoning = dict(req.reasoning) if isinstance(req.reasoning, dict) else {}
    if req.reasoning_effort and "effort" not in reasoning:
        reasoning["effort"] = req.reasoning_effort
    text = dict(req.text) if isinstance(req.text, dict) else {}
    text.setdefault("format", {"type": "text"})
    return {
        "instructions": req.instructions,
        "temperature": req.temperature,
        "top_p": req.top_p,
        "max_output_tokens": req.max_output_tokens,
        "tools": [t.model_dump(exclude_none=True) for t in (req.tools or [])],
        "tool_choice": req.tool_choice or "auto",
        "parallel_tool_calls": req.parallel_tool_calls,
        "text": text,
        "reasoning": {"effort": reasoning.get("effort"), "summary": None}
        if reasoning
        else {"effort": None, "summary": None},
        "truncation": req.truncation or "disabled",
        "store": bool(req.store),
        "background": bool(req.background or getattr(req, "background_run", False)),
        "previous_response_id": req.previous_response_id,
        # one tier is served, whatever was asked: the response names the one used
        "service_tier": "default",
        "user": req.user,
        "top_logprobs": req.top_logprobs or 0,
        "max_tool_calls": req.max_tool_calls,
        "prompt_cache_key": req.prompt_cache_key,
        "safety_identifier": req.safety_identifier,
        "metadata": req.metadata,
    }


def auto_truncate(messages: list, tokens: int, limit: int, count) -> tuple[list, int]:
    """``truncation="auto"``: drop the oldest non-system messages (and the tool results
    that would be left without their call) until the prompt fits, keeping the last turn: the last
    message and, when it is a tool result, the call it answers and that call's other results."""
    msgs = list(messages)
    while tokens > limit:
        keep_from = len(msgs) - 1
        while keep_from > 0 and msgs[keep_from].get("role") == "tool":
            keep_from -= 1
        idx = next(
            (i for i, m in enumerate(msgs[:keep_from]) if m.get("role") != "system"),
            None,
        )
        if idx is None:
            break
        del msgs[idx]
        while idx < len(msgs) - 1 and msgs[idx].get("role") == "tool":
            del msgs[idx]
        tokens = count(msgs)
    return msgs, tokens


def public_stored(payload: dict) -> dict:
    """Strip internal plumbing keys (``_owner``, ``_input_messages``, …) before
    returning a stored response to the client."""
    return {k: v for k, v in payload.items() if not k.startswith("_")}


# A cut-short generation (token limit, the request's timeout, the memory guard) is
# "incomplete", never "completed".
TRUNCATED_FINISH = ("length", "timeout", "memory_limit", "memory_exceeded")
INCOMPLETE_FINISH = (
    *TRUNCATED_FINISH,
    "cancel",
    "cancelled",
    "abort",
    "aborted",
    "error",
    "content_filter",
)


def enforce_tool_choice(req: ResponsesRequest, calls: list[dict]) -> list[dict]:
    """The tool_choice / parallel_tool_calls / max_tool_calls contract on a finished call list
    (chat's ``enforce_tool_choice``): a named function keeps only its own calls,
    ``parallel_tool_calls=false`` keeps the first, ``max_tool_calls`` caps the total."""
    if req.tool_choice == "none":
        return []  # tool_choice none: no call is surfaced (chat does the same)
    named = req.tool_choice.get("name") if isinstance(req.tool_choice, dict) else None
    if named:
        calls = [c for c in calls if c.get("name") == named]
    if req.parallel_tool_calls is False:
        calls = calls[:1]
    if req.max_tool_calls:
        calls = calls[: req.max_tool_calls]
    return calls


def apply_previous_response_chain(req, messages: list[dict], request) -> list[dict]:
    """Replay the stored ``previous_response_id`` chain (oldest first) into ``messages``: after a leading
    system message, before the new input. Shared by generation and ``/input_tokens``.
    Raises ``ContextError``: 404 for an unknown / foreign id, 400 for a chain past the hop cap."""
    if not req.previous_response_id:
        return messages
    from ..responses_context import ContextError, missing_chain_hop_error

    chain: list[dict] = []
    # Walk the chain back-to-front. Limit to _CHAIN_MAX_HOPS AND track visited ids to
    # prevent loops. : the cap alone only bounded a cycle — a repeated
    # previous_response_id (e.g. a self-referential or A↔B pair) would still
    # prepend the same turn up to 16 times, duplicating context. The `_seen` set
    # stops the walk at the first repeat (completes the comment's stated intent).
    _prev_id = req.previous_response_id
    _seen: set[str] = set()
    for _ in range(_CHAIN_MAX_HOPS):
        if not _prev_id or _prev_id in _seen:
            break
        _seen.add(_prev_id)
        _prev = stored_responses.get_stored_response(_prev_id)
        # SECURITY: ownership-gate the chain parent. Without this a
        # different API key could chain off another key's stored response id to
        # replay (and then exfiltrate) its private input/output. Mirrors the
        # GET /responses/{id} ownership guard. A foreign id reads as unknown.
        if not _prev or not stored_responses.owns_stored(request, _prev):
            # Any missing hop (evicted from the LRU, deleted mid-chain, foreign) is an
            # error: walking on with the newest turns only would answer from a silently
            # truncated history (the task statement is usually in the oldest turn).
            raise missing_chain_hop_error(req.previous_response_id, _prev_id)
        # Build this hop's turn as a UNIT in natural
        # order (user input(s) then the assistant reply) and prepend the whole unit.
        # The old code prepended user input but APPENDED assistant output, so a
        # 2-hop chain produced [u1, u2, a2, a1] instead of [u1, a1, u2, a2] —
        # every prior assistant turn clustered at the tail in reverse. Single-hop
        # happened to be correct, which hid it. We walk newest→oldest, so prepending
        # each older turn-block ahead of newer ones yields chronological order.
        _turn: list[dict] = []
        _stored_input = _prev.get("_input_messages")
        if _stored_input:
            _turn.extend(_stored_input)
        _rs_pending: list[str] = []
        # a failed / cancelled response has no finished assistant turn to replay (its
        # input still happened); incomplete (max_output_tokens) output is real history
        _outputs = (
            []
            if _prev.get("status") in ("failed", "cancelled")
            else _prev.get("output") or []
        )
        for out in _outputs:
            if out.get("type") == "reasoning":
                _rt = reasoning_text_of(out)
                if _rt:
                    _rs_pending.append(_rt)
                continue
            if out.get("role") == "assistant":
                for c in out.get("content") or []:
                    if c.get("type") == "output_text":
                        _amsg = {"role": "assistant", "content": c.get("text", "")}
                        if _rs_pending:
                            _amsg["reasoning_content"] = "\n".join(_rs_pending)
                            _rs_pending = []
                        _turn.append(_amsg)
            elif out.get("type") in (
                "web_search_call",
                "mcp_call",
                "code_interpreter_call",
                "shell_call",
                "shell_call_output",
                "custom_tool_call",
                "local_shell_call",
                "computer_call",
                "tool_search_call",
                "tool_search_output",
                "custom_tool_call_output",
            ):
                _turn.extend(
                    input_item_to_messages(out, _prev.get("_server_tool_texts"))
                )
            elif out.get("type") == "function_call":
                # Replay the prior tool call (stored as a top-level item with no
                # "role") so a chained agent loop remembers it requested the
                # tool — previously dropped, breaking multi-turn tool use.
                _call = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": out.get("call_id", "") or out.get("id", "") or "",
                            "type": "function",
                            "function": {
                                "name": out.get("name", "") or "",
                                "arguments": out.get("arguments", "") or "{}",
                            },
                        }
                    ],
                }
                if _rs_pending:  # it thought, then called: the call keeps the thought
                    _call["reasoning_content"] = "\n".join(_rs_pending)
                    _rs_pending = []
                _turn.append(_call)
        chain[0:0] = _turn
        _prev_id = _prev.get("previous_response_id")
    else:
        if (
            _prev_id
            and _prev_id not in _seen
            and stored_responses.get_stored_response(_prev_id)
        ):
            raise ContextError(
                400,
                f"previous_response_id chain is longer than {_CHAIN_MAX_HOPS} responses.",
                "previous_response_chain_too_long",
                "previous_response_id",
            )
    chain = coalesce_assistant_turns(chain, drop_trailing_empty=True)
    if chain:
        # Inject chain after the instructions but before the new input
        if req.instructions and messages and messages[0].get("role") == "system":
            messages = [messages[0]] + chain + messages[1:]
        else:
            messages = chain + messages
    return messages


def input_item_of(response_id: str, index: int, msg: dict) -> list[dict]:
    """The stored chat-format messages of a response as Responses input items (ids are stable:
    ``<response id>:<index>``). A tool-calling assistant turn becomes one ``function_call`` item per
    call, a ``tool`` message a ``function_call_output``; text becomes ``input_text`` parts."""
    role = msg.get("role", "user")
    if role == "tool":
        out = msg.get("content", "")
        return [
            {
                "id": f"fco_{response_id}_{index}",
                "type": "function_call_output",
                "call_id": msg.get("tool_call_id", "") or "",
                "output": out if isinstance(out, str) else json.dumps(out),
                "status": "completed",
            }
        ]
    items: list[dict] = []
    content = msg.get("content")
    parts: list[dict[str, Any]] = []
    if isinstance(content, str) and content:
        parts = [{"type": "input_text", "text": content}]
    elif isinstance(content, list):
        for p in content:
            if isinstance(p, dict) and p.get("type") in ("text", "input_text"):
                parts.append({"type": "input_text", "text": p.get("text", "")})
            elif isinstance(p, dict) and p.get("type") in ("image_url", "input_image"):
                url = p.get("image_url")
                url = url.get("url") if isinstance(url, dict) else url
                parts.append(
                    {"type": "input_image", "image_url": url, "detail": "auto"}
                )
    if parts or not msg.get("tool_calls"):
        items.append(
            {
                "id": f"msg_{response_id}_{index}",
                "type": "message",
                "role": role,
                "content": parts,
                "status": "completed",
            }
        )
    for k, tc in enumerate(msg.get("tool_calls") or []):
        fn = tc.get("function", {})
        items.append(
            {
                "id": f"fc_{response_id}_{index}_{k}",
                "type": "function_call",
                "call_id": tc.get("id", "") or "",
                "name": fn.get("name", ""),
                "arguments": fn.get("arguments", "") or "{}",
                "status": "completed",
            }
        )
    return items


def rendered_prompt_tokens(
    tok, messages: list[dict], tools=None, template_kwargs: dict | None = None
) -> int:
    """Tokens of the prompt the chat template renders for ``messages`` (+ native ``tools``), the way
    the engines render it: template, generation prompt, no double BOS; images at the engine's
    conservative per-image estimate."""
    from yunshu_engine.special_tokens import neutralize_special_text
    from yunshu_engine.tokens import IMAGE_TOKEN_ESTIMATE

    kw = {"tools": tools} if tools else {}
    kw.update(template_kwargs or {})
    messages = neutralize_special_text(messages, tok)
    try:
        prompt = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **kw
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"chat template failed: {exc}"
        ) from None
    bos = getattr(tok, "bos_token", None)
    add = not (isinstance(bos, str) and bos and prompt.startswith(bos))
    try:
        n = len(tok.encode(prompt, add_special_tokens=add))
    except TypeError:
        n = len(tok.encode(prompt))
    images = sum(
        1
        for m in messages
        if isinstance(m.get("content"), list)
        for p in m["content"]
        if isinstance(p, dict)
        and p.get("type") in ("image_url", "input_image", "image")
    )
    return n + images * IMAGE_TOKEN_ESTIMATE


def error_from_body(body: bytes) -> dict:
    """The real error of an error JSONResponse, as ``_mark_failed`` kwargs ({} if unparseable)."""
    try:
        err = json.loads(body).get("error")
    except (ValueError, AttributeError):
        return {}
    if not isinstance(err, dict) or not err.get("message"):
        return {}
    return {
        "message": str(err["message"]),
        "code": str(err.get("code") or "invalid_request_error"),
        "etype": str(err.get("type") or "invalid_request_error"),
    }


def tool_definitions(tools) -> list[ToolDefinition]:
    """Responses function tools as the chat tool definitions the tool prompt and the chat template take."""
    return [
        ToolDefinition(
            function=ToolFunction(
                name=t.name, description=t.description, parameters=t.parameters
            )
        )
        for t in tools
    ]


def chat_request_from_responses(req, messages, logit_bias) -> ChatCompletionRequest:
    """The Chat Completions request a multimodal Responses request runs as (``n=1``, no stream: the VLM
    engine speaks the chat surface and its answer is re-wrapped in the Responses shape)."""
    chat_response_format = req.response_format or None
    chat_messages = [
        ChatMessage(**{"role": "user", "content": "", **m}) for m in messages
    ]
    # Force stream=False / n=1: we wrap a single completion into the Responses shape.
    chat_req = ChatCompletionRequest(
        model=req.model,
        messages=chat_messages,
        max_tokens=req.max_output_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        top_k=req.top_k,
        min_p=req.min_p,
        top_n_sigma=req.top_n_sigma,
        repetition_penalty=req.repetition_penalty,
        frequency_penalty=req.frequency_penalty,
        presence_penalty=req.presence_penalty,
        min_tokens=req.min_tokens,
        ignore_eos=req.ignore_eos,
        suppress_tokens=req.suppress_tokens,
        logit_bias=logit_bias,
        seed=req.seed,
        enable_thinking=req.enable_thinking,
        thinking_budget=req.thinking_budget,
        reasoning_effort=req.reasoning_effort,
        stop=req.stop,
        stop_token_ids=req.stop_token_ids,
        logprobs=req.logprobs,
        top_logprobs=req.top_logprobs,
        spec_decode=req.spec_decode,
        n=1,
        stream=False,
        stream_options=None,
        tools=tool_definitions(req.tools) if req.tools else None,
        tool_choice=chat_tool_choice(req.tool_choice),
        parallel_tool_calls=req.parallel_tool_calls,
        logits_processors=req.logits_processors,
        response_format=chat_response_format,
        xtc_probability=req.xtc_probability,
        xtc_threshold=req.xtc_threshold,
        **sampler_extras(req),
        lora_adapter=req.lora_adapter,
        chinese_english_penalty=req.chinese_english_penalty,
        user=req.user,
        timeout=req.timeout,
        grammar=req.grammar,
        prompt_cache_key=req.prompt_cache_key,
        cache_salt=req.cache_salt,
        prompt_cache_retention=req.prompt_cache_retention,
        prompt_cache_options=req.prompt_cache_options,
    )
    return chat_req


@dataclass
class VlmResponse:
    """A chat completion re-wrapped as a Responses object, with what the event replay needs."""

    payload: dict
    status: str
    finish: str
    final_output: list
    reasoning: str | None
    reasoning_item: dict | None
    rs_id: str | None
    msg_id: str
    msg_idx: int
    text: str
    tool_calls: list
    usage: tuple[int, int, int, int]


def vlm_response(req, chat_data: dict, response_id: str) -> VlmResponse:
    """The Responses object of a finished (non-stream) chat completion of a multimodal request."""
    choice0 = (chat_data.get("choices") or [{}])[0]
    msg = choice0.get("message", {}) or {}
    text = msg.get("content") or ""
    reasoning = msg.get("reasoning_content")
    finish = choice0.get("finish_reason") or "stop"
    usage = chat_data.get("usage", {}) or {}
    pt = int(usage.get("prompt_tokens", 0) or 0)
    ct = int(usage.get("completion_tokens", 0) or 0)
    rt = int(
        (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
    )
    cached = int(
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    )
    status = "incomplete" if finish in INCOMPLETE_FINISH else "completed"

    text_s = text if getattr(req, "_custom_raw_input", False) else text.strip()
    msg_id = f"msg-{uuid.uuid4().hex[:24]}"
    content_parts: list[dict[str, Any]] = [
        {"type": "output_text", "text": text_s, "annotations": []}
    ]
    # reasoning is a SEPARATE output item (rs_ id) preceding the message —
    # OpenAI Responses spec shape — not a content part of the message.
    rs_id = f"rs-{uuid.uuid4().hex[:24]}" if reasoning else None
    reasoning_item = (
        {
            "type": "reasoning",
            "id": rs_id,
            "summary": [{"type": "summary_text", "text": reasoning}],
            **seal_extra(req, reasoning),
            "status": "completed",
        }
        if reasoning
        else None
    )
    message_item = {
        "type": "message",
        "id": msg_id,
        "role": "assistant",
        "content": content_parts,
        "status": "completed",
    }
    msg_idx = 1 if reasoning_item else 0
    final_output = ([reasoning_item] if reasoning_item else []) + [message_item]
    for call in msg.get("tool_calls") or []:
        fn = call.get("function") or {}
        final_output.append(
            {
                "type": "function_call",
                "id": f"fc-{uuid.uuid4().hex[:24]}",
                "call_id": call.get("id") or f"call_{uuid.uuid4().hex[:24]}",
                "name": fn.get("name", ""),
                "arguments": fn.get("arguments", "{}"),
                "status": "completed" if status == "completed" else "incomplete",
            }
        )
    payload = {
        "id": response_id,
        "object": "response",
        **config_echo(req),
        "created_at": int(time.time()),
        "completed_at": int(time.time()),
        "model": req.model,
        "status": status,
        "output": final_output,
        "metadata": req.metadata,
        "usage": {
            "input_tokens": pt,
            "output_tokens": ct,
            "total_tokens": pt + ct,
            "output_tokens_details": {"reasoning_tokens": rt},
            "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": 0},
        },
    }
    return VlmResponse(
        payload,
        status,
        finish,
        final_output,
        reasoning,
        reasoning_item,
        rs_id,
        msg_id,
        msg_idx,
        text_s,
        msg.get("tool_calls") or [],
        (pt, ct, rt, cached),
    )


async def vlm_replay_events(req, r: VlmResponse):
    """The ``response.*`` event sequence of a finished multimodal response (one delta for the text)."""
    response_id = r.payload["id"]
    status, finish, final_output = r.status, r.finish, r.final_output
    reasoning, reasoning_item, rs_id = r.reasoning, r.reasoning_item, r.rs_id
    msg_id, msg_idx, text_s = r.msg_id, r.msg_idx, r.text
    pt, ct, rt, cached = r.usage
    _seq = 0

    def _s():
        nonlocal _seq
        v = _seq
        _seq += 1
        return v

    yield format_responses_created(response_id, req.model, seq=_s())
    yield format_responses_in_progress(response_id, req.model, seq=_s())
    # emit the reasoning item (output_index 0) first when present, then the
    # message at output_index `msg_idx` (1 if reasoning, else 0).
    if reasoning_item is not None:
        yield format_responses_output_item_added(
            response_id,
            req.model,
            item_id=rs_id,
            output_index=0,
            seq=_s(),
            item_type="reasoning",
        )
        yield (
            "event: response.reasoning_summary_part.added\ndata: "
            + json.dumps(
                {
                    "type": "response.reasoning_summary_part.added",
                    "item_id": rs_id,
                    "output_index": 0,
                    "summary_index": 0,
                    "part": {"type": "summary_text", "text": ""},
                    "sequence_number": _s(),
                }
            )
            + "\n\n"
        )
        yield (
            "event: response.reasoning_summary_text.delta\ndata: "
            + json.dumps(
                {
                    "type": "response.reasoning_summary_text.delta",
                    "item_id": rs_id,
                    "output_index": 0,
                    "summary_index": 0,
                    "delta": reasoning,
                    "sequence_number": _s(),
                }
            )
            + "\n\n"
        )
        yield (
            "event: response.reasoning_summary_text.done\ndata: "
            + json.dumps(
                {
                    "type": "response.reasoning_summary_text.done",
                    "item_id": rs_id,
                    "output_index": 0,
                    "summary_index": 0,
                    "text": reasoning,
                    "sequence_number": _s(),
                }
            )
            + "\n\n"
        )
        yield (
            "event: response.reasoning_summary_part.done\ndata: "
            + json.dumps(
                {
                    "type": "response.reasoning_summary_part.done",
                    "item_id": rs_id,
                    "output_index": 0,
                    "summary_index": 0,
                    "part": {"type": "summary_text", "text": reasoning},
                    "sequence_number": _s(),
                }
            )
            + "\n\n"
        )
        yield (
            "event: response.output_item.done\ndata: "
            + json.dumps(
                {
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": reasoning_item,
                    "sequence_number": _s(),
                }
            )
            + "\n\n"
        )
    yield format_responses_output_item_added(
        response_id, req.model, item_id=msg_id, output_index=msg_idx, seq=_s()
    )
    yield format_responses_content_part_added(
        item_id=msg_id, output_index=msg_idx, content_index=0, seq=_s()
    )
    if text_s:
        yield format_responses_text_delta(
            delta=text_s,
            item_id=msg_id,
            output_index=msg_idx,
            content_index=0,
            seq=_s(),
        )
    yield format_responses_text_done(
        text=text_s, item_id=msg_id, output_index=msg_idx, content_index=0, seq=_s()
    )
    yield format_responses_content_part_done(
        item_id=msg_id, text=text_s, output_index=msg_idx, content_index=0, seq=_s()
    )
    yield format_responses_output_item_done(
        item_id=msg_id, text=text_s, output_index=msg_idx, seq=_s()
    )
    if status == "incomplete":
        yield format_responses_incomplete(
            response_id,
            req.model,
            reason="max_output_tokens" if finish in TRUNCATED_FINISH else finish,
            output=final_output,
            input_tokens=pt,
            output_tokens=ct,
            total_tokens=pt + ct,
            reasoning_tokens=rt,
            cached_tokens=cached,
            seq=_s(),
        )
    else:
        yield format_responses_completed(
            response_id,
            req.model,
            output=final_output,
            input_tokens=pt,
            output_tokens=ct,
            total_tokens=pt + ct,
            reasoning_tokens=rt,
            cached_tokens=cached,
            seq=_s(),
        )


def _error_body(message: str, code: str, *, param: str | None = None) -> dict:
    err = {"message": message, "type": "invalid_request_error"}
    if param is not None:
        err["param"] = param
    err["code"] = code
    return {"error": err}


def response_not_found(response_id: str, suffix: str = "") -> dict:
    """The 404 body of an unknown (or foreign: the id space is not enumerable) response id."""
    return _error_body(
        f"Response with id '{response_id}' not found{suffix}", "response_not_found"
    )


NOT_STREAMABLE = _error_body(
    "Only responses created with background=true and "
    "stream=true can be streamed again.",
    "response_not_streamable",
    param="stream",
)
FRAMES_DROPPED = _error_body(
    "Older frames of this stream were dropped by the per-stream "
    "cap; starting_after is older than the oldest kept frame.",
    "stream_frames_dropped",
    param="starting_after",
)


def input_items_page(
    payload: dict,
    response_id: str,
    limit: int,
    order: str,
    after: str | None,
    before: str | None,
) -> tuple[int, dict]:
    """``(status, body)`` of one page of a stored response's input items (cursor pagination)."""
    if not 1 <= limit <= 100 or order not in ("asc", "desc"):
        return 400, _error_body(
            "limit must be 1-100 and order 'asc' or 'desc'",
            "invalid_value",
            param="limit" if not 1 <= limit <= 100 else "order",
        )
    items: list[dict] = list(payload.get("_client_input_items") or [])
    if "_client_input_items" not in payload:
        for i, m in enumerate(payload.get("_input_messages") or []):
            items.extend(input_item_of(response_id, i, m))
    if order == "desc":
        items.reverse()
    ids = [it["id"] for it in items]
    for cursor, name in ((after, "after"), (before, "before")):
        if cursor is not None and cursor not in ids:
            return 404, _error_body(
                f"Item '{cursor}' not found", "item_not_found", param=name
            )
    lo = ids.index(after) + 1 if after is not None else 0
    hi = ids.index(before) if before is not None else len(items)
    items = items[lo:hi]
    page = items[:limit]
    return 200, {
        "object": "list",
        "data": page,
        "first_id": page[0]["id"] if page else None,
        "last_id": page[-1]["id"] if page else None,
        "has_more": len(items) > limit,
    }


async def fit_prompt(req, messages: list, engine: GatewayEngine) -> tuple[list, Any]:
    """Reject a prompt over the context window (400) or too large to prefill (413) before generation,
    apply ``truncation="auto"`` and the token budget. Returns the (possibly truncated) messages and
    the engine's tokenizer."""
    _tok = getattr(engine, "_tokenizer", None) or getattr(engine, "tokenizer", None)
    try:
        from ..streaming import validate_context_window, validate_prefill_memory

        # tool definitions (rendered natively or injected below) are not in `messages` yet
        from ..token_budget import (
            count_prompt_tokens,
            count_prompt_tokens_async,
            estimate_tools_tokens,
        )

        _tools_est = estimate_tools_tokens(req.tools)
        _est = await count_prompt_tokens_async(messages, _tok) + _tools_est
        if req.truncation == "auto":
            from ..streaming import get_max_context_window

            _ctx = get_max_context_window(req.model, engine)
            if _ctx and _est > _ctx:
                _room = _ctx - min(req.max_output_tokens, _ctx // 4)
                _before, _est_before = messages, _est
                messages, _est = await asyncio.to_thread(
                    auto_truncate,
                    messages,
                    _est,
                    _room,
                    lambda ms: count_prompt_tokens(ms, _tok) + _tools_est,
                )
                if len(messages) < len(_before):
                    # never silent: what was dropped goes to x_yunshu.context_policy
                    from yunshu_engine.context_budget import (
                        publish_report,
                        removal_report,
                    )

                    publish_report(
                        removal_report(
                            "truncation_auto",
                            _before,
                            messages,
                            _est_before,
                            _est,
                            _room,
                        )
                    )
        validate_context_window(_est, req.model, engine)
        validate_prefill_memory(_est)
        from ..token_budget import plan_for_engine

        _tb = plan_for_engine(
            _est,
            req.max_output_tokens,
            req.thinking_budget,
            req.model,
            engine,
            source=(
                SOURCE_REQUEST
                if {"max_output_tokens", "max_completion_tokens", "max_tokens"}
                & req.model_fields_set
                else default_source()
            ),
        )
        if _tb is not None and _tb.clamped:
            req.max_output_tokens = _tb.max_tokens_granted
            req.thinking_budget = _tb.thinking_budget_granted
    except HTTPException:
        raise
    except Exception:
        # the engine still refuses an over-window prompt on its exact token count; the gateway's early 400 / 413 and the
        # token budget are what is skipped here: counted and logged, never silent
        from yunshu_engine import fallbacks

        fallbacks.record(
            "prompt_size_validation_skipped",
            lambda: (
                "the gateway's prompt-size guard raised; the engine's exact window check still applies"
            ),
        )
        logger.warning("prompt-size validation skipped", exc_info=True)
    return messages, _tok


async def model_not_found_events(model: str):
    """The SSE frames of a stream whose model is unknown (terminal errors keep SSE framing)."""
    _err_response_id = f"resp-{uuid.uuid4().hex[:24]}"
    _err_model = model

    yield format_responses_created(_err_response_id, _err_model, seq=1).encode("utf-8")
    yield format_responses_in_progress(_err_response_id, _err_model, seq=2).encode(
        "utf-8"
    )
    yield format_responses_failed(
        _err_response_id,
        _err_model,
        error_code="model_not_found",
        error_message=f"Model '{_err_model}' not found",
        seq=3,
    ).encode("utf-8")
    yield b"data: [DONE]\n\n"


def plan_tools(req, messages: list, engine: GatewayEngine) -> tuple[list, list | None]:
    """Where the request's function tools go: ``(messages, native)``. ``native`` is the definition list
    the chat template renders itself (Qwen3.x: the model's own tool-call format, not an injected JSON
    prompt it may half-follow); otherwise the tool prompt is injected into ``messages``."""
    from .chat_dialect import inject_tool_system_prompt, vlm_renders_tools

    if not req.tools:
        return messages, None
    tools = tool_definitions(req.tools)
    if (
        req.tool_choice in (None, "auto") or forced_by_grammar(req)
    ) and vlm_renders_tools(engine):
        return messages, [t.model_dump() for t in tools]
    return (
        inject_tool_system_prompt(
            messages,
            tools,
            tool_choice=chat_tool_choice(req.tool_choice),
            parallel_tool_calls=req.parallel_tool_calls,
            engine=engine,
        ),
        None,
    )


def uses_client_tools(req, request) -> bool:
    """Whether the request runs on the client-tools loop (custom / tool_search / loaded tools)."""
    from ..responses_client_tools import declarations, is_client_kind

    _client_defs = declarations(req.tools)
    if isinstance(req.input, list):
        for item in req.input:
            if item.type in ("tool_search_output", "additional_tools"):
                _client_defs.update(declarations(getattr(item, "tools", [])))
    _loaded_previous = False
    if req.previous_response_id:
        previous = stored_responses.get_stored_response(req.previous_response_id)
        _loaded_previous = bool(
            previous
            and stored_responses.owns_stored(request, previous)
            and previous.get("_loaded_tools")
        )
    return bool(
        any(is_client_kind(d) for d in _client_defs.values())
        or _loaded_previous
        or (
            isinstance(req.input, list)
            and any(
                i.type in ("tool_search_output", "additional_tools") for i in req.input
            )
            and bool(_client_defs)
        )
    )


def with_storage_keys(
    payload: dict, input_messages, previous_response_id, owner: str
) -> dict:
    """A response payload plus the keys the store keeps for ``previous_response_id`` chaining: this
    hop's own input messages, the predecessor id and the owner."""
    stored = dict(payload)
    stored["_input_messages"] = input_messages
    stored["previous_response_id"] = previous_response_id
    stored["_owner"] = owner
    return stored


def stream_stored_payload(
    req, enc, response_id: str, own_inputs, messages: list, owner: str
) -> dict:
    """The stored payload of a finished streamed response (the encoder's final state)."""
    return {
        "id": response_id,
        "object": "response",
        **config_echo(req),
        "created_at": int(time.time()),
        "completed_at": int(time.time()),
        "model": req.model,
        "status": enc.terminal_status,
        "output": enc.final_output,
        "metadata": req.metadata,
        "usage": responses_usage(
            enc.prompt_tokens,
            enc.completion_tokens,
            enc.reasoning_tokens,
            enc.cached_tokens,
        ),
        # Stash the raw input + predecessor id so previous_response_id
        # chaining can rebuild the full conversation on follow-up.
        "_input_messages": (
            own_inputs
            if own_inputs is not None
            else [
                m
                for m in own_input_messages(messages, req.instructions)
                if m.get("role") != "assistant"
            ]
        ),
        "previous_response_id": req.previous_response_id,
        "_owner": owner,
    }


def tool_streamer_for(req, engine: GatewayEngine):
    """Holds tool-call markup back from ``response.output_text.delta`` (a ToolCallStreamer, as on chat) so
    the delta stream stays clean; the encoder keeps the RAW text (end-of-stream tool extraction)."""
    if not req.tools:
        return None
    from yunshu_engine.tool_call_streamer import ToolCallStreamer
    from yunshu_engine.tool_format import tool_formats

    _tc_forced = (
        req.tool_choice.get("name") if isinstance(req.tool_choice, dict) else None
    )
    return ToolCallStreamer(
        tool_formats(engine),
        forced_tool_name=_tc_forced,
        allow_parallel=req.parallel_tool_calls,
        max_calls=req.max_tool_calls,
        tools=req.tools,
        incremental=bool(req.stream),
        recover_text=True,
    )


def resolve_tool_calls(
    req, engine: GatewayEngine, streamer, text, finish_reason, matched_stop=None
):
    """The end-of-stream tool calls and the visible text (a forced choice with no call fails)."""
    tool_calls = None
    clean_text = text
    if req.tools and streamer is not None:
        tool_calls = streamer.calls
        clean_text = "".join(streamer.text_parts)
    elif req.tools:
        from yunshu_engine.tool_format import (
            output_was_cut,
            parse_tool_output,
            tool_formats,
        )

        # with a ToolCallStreamer, its flush() already recorded this response's outcome
        tool_calls, _clean = parse_tool_output(
            text,
            tool_formats(engine),
            req.tools,
            record=streamer is None,
            cut=output_was_cut(finish_reason, matched_stop),
        )
        # dropped markup leaves the text even when no call survived (unchanged text otherwise)
        clean_text = _clean
    if tool_calls:
        tool_calls = enforce_tool_choice(req, tool_calls)
    require_forced_call(req, tool_calls, finish_reason)
    return tool_calls, clean_text


def queued_payload(req, response_id: str, owner: str) -> dict:
    """The stored ``queued`` response a background request answers with at once."""
    return {
        "id": response_id,
        "object": "response",
        **config_echo(req),
        "created_at": int(time.time()),
        "model": req.model,
        "status": "queued",
        "output": [],
        "metadata": req.metadata,
        "_owner": owner,
        **(
            {"conversation": {"id": getattr(c, "get", lambda _: c)("id")}}
            if (c := req.conversation)
            else {}
        ),
    }


def failed_payload(queued: dict, message: str, code: str, etype: str) -> dict:
    """The queued response turned ``failed`` (pollers must not wait on ``queued`` forever)."""
    return {
        **{k: v for k, v in queued.items()},
        "status": "failed",
        "completed_at": int(time.time()),
        "error": {
            "message": message,
            "type": etype,
            "code": code,
        },
    }


def prewarm_object(req, prefilled: dict, response_id: str) -> dict:
    """The response object of a ``generate: false`` prewarm: the 1-token prefill's usage, no output."""
    usage = prefilled.get("usage") or {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    }
    usage = dict(usage)
    usage["output_tokens"] = 0
    usage["total_tokens"] = usage.get("input_tokens", 0)
    created = int(time.time())
    return {
        "id": response_id,
        "object": "response",
        "created_at": created,
        "status": "completed",
        "model": req.model,
        "output": [],
        "usage": usage,
        "previous_response_id": req.previous_response_id,
        "store": bool(req.store),
        "x_yunshu": {"prewarm": True},
    }


async def fold_response_choice(rnd: Round, body: ResponsesBody, tok) -> None:
    """Drive one choice's round to its end, folding the encoder's events into ``body``."""
    enc, events = rnd.encoder, cast(Any, rnd.events)
    try:
        async for ev in events:
            for event in enc.feed(ev, events.state):
                body.add(event)
        for event in enc.finish(events.state):
            body.add(event)
        reasoning = enc.reasoning_tokens
        if enc.thinking and reasoning == 0 and tok is not None:
            # a model whose reasoning markup the engine does not count: the detail is derived from
            # the reasoning text, a subset of the completion tokens
            with contextlib.suppress(Exception):
                reasoning = min(len(tok.encode(enc.thinking)), enc.completion_tokens)
        body.usage = (
            enc.prompt_tokens,
            enc.completion_tokens,
            reasoning,
            enc.cached_tokens,
        )
    finally:
        await rnd.aclose()


def own_input_messages(messages: list[dict], instructions=None) -> list[dict]:
    """This hop's own input, before ``previous_response_id`` chaining mutates ``messages``."""
    # Snapshot THIS hop's own input before previous_response_id chaining mutates
    # `messages` (MED). Storing the post-chain `messages` as
    # `_input_messages` made multi-hop chains replay older turns twice (the
    # walk-back both read this hop's stored input AND followed previous_response_id
    # to the same older response). We persist only this hop's new user input.
    # Only the request's `instructions` are excluded (they apply to one response and must
    # not reappear when a later hop replays this turn). System/developer items of the input
    # are conversation items: the replayed prompt has to carry them where this one did.
    # The assistant turns of the input stay too: dropping one that carries `tool_calls`
    # left its `tool` result orphaned on chain replay. They are distinct from this
    # response's generated `output` (replayed separately), so nothing is counted twice.
    if instructions and messages and messages[0].get("role") == "system":
        return list(messages[1:])
    return list(messages)


def memory_abort_args(exc: Exception) -> tuple[str, str]:
    """The ``response.failed`` code and message of a memory failure, one answer for both Responses
    stream sites (the dialect's round and the server-tool round) so neither invents its own wording:
    a prompt that does not fit is the request's fault, a refusal that asks for a retry names itself
    and the classifier's message says how long to wait, anything else is the device running out."""
    from .errors import classify

    prompt_body = openai_prompt_too_long(exc)
    if prompt_body is not None:
        return "context_length_exceeded", prompt_body["error"]["message"]
    info = classify(exc)
    if info.retryable:
        return info.kind, info.message
    return "server_error", "Insufficient GPU memory"


def abort_frames(enc, exc: Exception) -> list[bytes]:
    """The terminal SSE frames of a stream that failed: the encoder's ``response.failed`` and [DONE]."""
    if isinstance(exc, MemoryError):
        events = enc.abort(*memory_abort_args(exc))
    else:
        refused = isinstance(exc, TemplateRefusalError)
        events = enc.abort(
            "invalid_request_error" if refused else "server_error",
            str(exc)
            if refused or isinstance(exc, EngineStreamError)
            else "Internal server error",
        )
    return [to_sse(d).encode("utf-8") for d in events] + [b"data: [DONE]\n\n"]


def open_failure_frames(exc: Exception) -> list[bytes]:
    """The terminal frames of a stream that failed before it had an encoder (its open raised, the
    200 header is already out): the Responses ``error`` event, then [DONE]."""
    import json

    from .errors import openai_error, public_failure

    err = openai_error(public_failure(exc))[1]["error"]
    event = {
        "type": "error",
        "code": err.get("code") or err.get("type"),
        "message": err["message"],
        "param": err.get("param"),
        "sequence_number": 0,
    }
    return [
        f"event: error\ndata: {json.dumps(event)}\n\n".encode(),
        b"data: [DONE]\n\n",
    ]


def count_request(body) -> ResponsesRequest:
    """The Responses request of an ``/input_tokens`` body (400 on a body that is not a valid request)."""
    from pydantic import ValidationError

    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="body must be a JSON object")
    body.setdefault("model", "")
    try:
        return ResponsesRequest.model_validate(body)
    except ValidationError as exc:
        e = exc.errors()[0]
        loc = ".".join(str(x) for x in e.get("loc", ()))
        raise HTTPException(status_code=400, detail=f"{loc}: {e.get('msg')}") from None


def resolve_input_file_refs(req, file_access):
    """``(req, None)`` with every ``file_id`` input resolved, or ``(req, (status, body))`` when a file
    the caller may not see (or that is gone) is referenced. ``file_access()`` is the caller's
    file-visibility context manager."""
    if not isinstance(req.input, list):
        return req, None
    from ..file_refs import FileRefError, has_file_refs, resolve_file_refs

    _raw_items = [i.model_dump() if hasattr(i, "model_dump") else i for i in req.input]
    if not has_file_refs(_raw_items):
        return req, None
    try:
        with file_access():
            _resolved = resolve_file_refs(_raw_items)
        req = req.model_copy(
            update={"input": [ResponseInputText(**i) for i in _resolved]}
        )
    except FileRefError as exc:
        return req, (
            exc.status,
            {
                "error": {
                    "message": exc.message,
                    "type": "invalid_request_error",
                    "code": "file_not_found" if exc.status == 404 else None,
                }
            },
        )
    return req, None


BG_STREAMS_BUSY = {
    "error": {
        "message": "Too many background streams are running; retry when one finishes.",
        "type": "rate_limit_error",
        "code": "rate_limit_exceeded",
    }
}


async def prewarm_events(obj: dict):
    """The three events of a ``generate: false`` prewarm stream."""
    started = {**obj, "status": "in_progress", "usage": None}
    events = [
        ("response.created", started),
        ("response.in_progress", started),
        ("response.completed", obj),
    ]
    for seq, (name, body) in enumerate(events):
        yield (
            f"event: {name}\ndata: "
            + json.dumps({"type": name, "response": body, "sequence_number": seq})
            + "\n\n"
        ).encode()


def cancel_reply(stored: dict) -> tuple[dict, dict | None]:
    """``(reply, marker)`` of a cancel on a stored response. A cancel for a BACKGROUND response can
    arrive during the ``queued`` window, before the runner registered with the request tracker, so
    the tracker had nothing to signal: ``marker`` is the cancelled payload to persist (the runner
    re-reads the stored status and bails before generating; the reply is the cancelled response, as
    the hosted API returns, not the in_progress snapshot, and the generation finishing later sees
    the marker and leaves it alone). An already-terminal stored status is surfaced unchanged
    (``marker`` None)."""
    if stored.get("status") in ("queued", "in_progress"):
        _cancel_payload = dict(stored)
        _cancel_payload["status"] = "cancelled"
        _cancel_payload["completed_at"] = int(time.time())
        return public_stored(_cancel_payload), _cancel_payload
    return public_stored(stored), None


def cancelled_envelope(response_id: str) -> dict:
    """The reply to a cancel that signalled an in-flight generation not yet stored."""
    return {
        "id": response_id,
        "object": "response",
        "created_at": int(time.time()),
        "model": "",
        "status": "cancelled",
        "output": [],
    }
