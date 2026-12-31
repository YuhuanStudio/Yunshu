"""OpenAI Responses ``input`` -> chat messages (the one request-side conversion every Responses path uses)."""

from __future__ import annotations

import asyncio
import json
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from yunshu_common.big_text import BODY_MIN, decode_base64
from yunshu_engine.serving.lease_scope import clear_with_request

from ...reasoning_token import reasoning_text_of
from ..request import RequestError
from .history_parts import fold_history_parts
from .openai_messages import video_url_of

if TYPE_CHECKING:
    from .responses import ResponsesRequest


def _input_item_to_messages(item: dict, texts: dict | None = None) -> list[dict]:
    # Non-message items (web_search_call, mcp_call, custom tool calls) are converted by the server-tool
    # module; imported lazily so the wire package never loads server_tools at import time.
    from ...server_tools.responses_loop import input_item_to_messages

    return input_item_to_messages(item, texts)


# PDFs of this request's input, parsed once and off the event loop: the conversion below runs several
# times per request, on the loop, and only looks them up.
_PARSED: ContextVar[dict[tuple | None, str] | None] = ContextVar(
    "input_pdfs", default=None
)


def _file_blocks(value: Any):
    if hasattr(value, "model_dump"):
        value = value.model_dump()
    if isinstance(value, dict):
        if value.get("type") == "input_file":
            yield value
            return
        value = list(value.values())
    if isinstance(value, list):
        for v in value:
            yield from _file_blocks(v)


def _pdf_key(block: dict) -> tuple | None:
    """Names an inline PDF within one request, without reading it again (a string keeps its hash)."""
    data = block.get("file_data")
    if not isinstance(data, str) or not data.startswith("data:application/pdf"):
        return None
    return block.get("filename"), len(data), hash(data)


async def extract_input_files(items: Any) -> None:
    """Parse the PDFs of a request's input before it is converted. Busy, too large and too slow are the
    client's errors; an unreadable file stays a note to the model."""
    # a dict of its own: a background response runs on after the request that started it has ended and emptied the first
    parsed = dict(_PARSED.get() or {})
    _PARSED.set(parsed)
    clear_with_request(parsed)
    for block in _file_blocks(items):
        key = _pdf_key(block)
        if key is None or key in parsed:
            continue
        if len(block["file_data"]) < BODY_MIN:
            decoded = _decode_input_file(block)
        else:
            decoded = await asyncio.to_thread(_decode_input_file, block)
        if decoded and decoded[1] == "application/pdf":
            parsed[key] = await asyncio.to_thread(
                _pdf_input_text, decoded[0], decoded[2]
            )


def _decode_input_file(block: dict) -> tuple[str, str, bytes] | None:
    """``(name, mime, bytes)`` of an ``input_file`` part that carries ``file_data``."""
    data = block.get("file_data")
    if not isinstance(data, str) or not data:
        return None
    mime = "text/plain"
    payload = data
    if data.startswith("data:"):
        head, _, payload = data.partition(",")
        mime = head[5:].split(";")[0] or "text/plain"
    try:
        raw = decode_base64(payload)
    except Exception:
        return None
    return block.get("filename") or "file", mime, raw


def _pdf_input_text(name: str, raw: bytes) -> str:
    # The same text-layer ingestion chat file parts and Anthropic documents use.
    from fastapi import HTTPException

    from ...file_ingest import pdf_text_block

    try:
        text, _ = pdf_text_block(name, raw)
    except HTTPException as exc:
        if exc.status_code != 400:
            raise
        text = ""
    if text:
        return text
    return f"[file: {name} (PDF without a text layer) cannot be read as text by this model]"


def input_file_text(block: dict) -> str:
    """Text of an ``input_file`` part: a text file's content inline, else a note the model can act on."""
    data = block.get("file_data")
    if not isinstance(data, str) or not data:
        return ""
    if (done := (_PARSED.get() or {}).get(_pdf_key(block))) is not None:
        return done
    decoded = _decode_input_file(block)
    if decoded is None:
        return ""
    name, mime, raw = decoded
    if mime.startswith("text/") or mime in (
        "application/json",
        "application/xml",
        "application/x-yaml",
    ):
        from ...file_ingest import text_of

        return f"[file: {name}]\n{text_of(raw)}"
    if mime == "application/pdf":
        return _pdf_input_text(name, raw)
    return f"[file: {name} ({mime}) cannot be read as text by this model]"


#: Content part types of a Responses ``input`` item: OpenAI's, then audio and video as vLLM and mlx-vlm spell them.
_INPUT_PART_TYPES = (
    "input_text",
    "output_text",
    "summary_text",
    "refusal",
    "text",
    "input_image",
    "image_url",
    "computer_screenshot",
    "input_file",
    "input_audio",
    "audio_url",
    "input_video",
    "video_url",
    "video",
    "video_file",
)


def extract_input_text(content) -> str | list:
    """Flatten OpenAI Responses content blocks to text.

    Responses API content blocks look like:
      [{"type": "input_text", "text": "Hi"}, {"type": "input_image", "image_url":...}]
    The OpenAI chat protocol downstream expects either a string or a
    list of {type, text/image_url} blocks. Previously the handler kept
    the raw list-of-dicts and the model literally saw the stringified
    Python dict (BUG-1 from agent deep verify).
    """
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)
    # build the multimodal list in DOCUMENT ORDER (append text AND media
    # as encountered). The old code appended media then insert(0, text) for every
    # text part — moving ALL text ahead of media AND reversing text order, so
    # "[text A, image, text B]" became "[B, A, image]". Position of text relative
    # to an image is semantically meaningful for VLMs (and chat/completions
    # preserves it), so the scrambled layout caused wrong grounding + cross-endpoint
    # divergence.
    text_parts: list[str] = []
    multimodal: list[dict] = []
    has_media = False
    for block in content:
        if not isinstance(block, dict):
            s = str(block)
            text_parts.append(s)
            multimodal.append({"type": "text", "text": s})
            continue
        btype = block.get("type", "")
        if btype in ("input_text", "text", "output_text", "summary_text", "refusal"):
            t = block.get("refusal" if btype == "refusal" else "text", "")
            if t:
                text_parts.append(t)
                part = {"type": "text", "text": t}
                if block.get("prompt_cache_breakpoint"):
                    part["prompt_cache_breakpoint"] = block["prompt_cache_breakpoint"]
                multimodal.append(part)
        elif btype in ("input_image", "image_url", "computer_screenshot"):
            has_media = True
            # Unwrap a nested {"url": ...} (clients reusing the chat shape) — a raw
            # dict would crash _extract_images' url.startswith or be dropped.
            iu = block.get("image_url")
            url = iu.get("url") if isinstance(iu, dict) else iu
            url = url or block.get("url")
            multimodal.append({"type": "image_url", "image_url": {"url": url}})
        elif btype == "input_file":
            txt = input_file_text(block)
            if txt:
                text_parts.append(txt)
                multimodal.append({"type": "text", "text": txt})
        elif btype == "input_audio":
            has_media = True
            multimodal.append(
                {"type": "input_audio", "input_audio": block.get("input_audio", block)}
            )
        elif btype == "audio_url":
            has_media = True
            multimodal.append(
                {"type": "audio_url", "audio_url": block.get("audio_url", {})}
            )
        elif btype in ("input_video", "video_url", "video"):
            has_media = True
            multimodal.append(
                {"type": "video_url", "video_url": {"url": video_url_of(block)}}
            )
        elif btype == "video_file":
            has_media = True
            multimodal.append(block)
        else:
            raise RequestError(
                f"input: invalid content part type {btype!r}. Supported values are: "
                f"{', '.join(repr(t) for t in _INPUT_PART_TYPES)}"
            )
    if has_media or any(p.get("prompt_cache_breakpoint") for p in multimodal):
        return multimodal
    return "\n".join(text_parts)


def coalesce_assistant_turns(
    messages: list[dict], *, drop_trailing_empty: bool = False
) -> list[dict]:
    """Rebuild one assistant turn from the Responses items one response generated.

    A response with parallel tool calls is output as [reasoning, message(text=""),
    function_call, function_call ...]; replayed item by item that becomes a blank assistant
    turn plus one assistant turn per call, whereas the model generated ONE turn. The chat
    template then renders a history the model never produced (and the prefix cache diverges
    at the previous turn on every tool loop). Here an empty-text assistant message is dropped
    (its reasoning moves to the following assistant message) and a tool-call-only assistant
    message joins the assistant message right before it. A trailing empty message is kept
    unless ``drop_trailing_empty`` (a chain replay is always followed by the new input)."""
    out: list[dict] = []
    carry: str | None = None
    last = len(messages) - 1
    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            out.append(m)
            continue
        if carry:
            rc = m.get("reasoning_content")
            m = {**m, "reasoning_content": f"{carry}\n{rc}" if rc else carry}
            carry = None
        tool_calls = m.get("tool_calls")
        if not tool_calls and m.get("content") == "":
            nxt = messages[i + 1] if i < last else None
            if nxt is not None and nxt.get("role") == "assistant":
                carry = m.get("reasoning_content")
                continue
            if (nxt is not None or drop_trailing_empty) and not m.get(
                "reasoning_content"
            ):
                continue
        prev = out[-1] if out else None
        if (
            tool_calls
            and m.get("content") == ""
            and prev is not None
            and prev.get("role") == "assistant"
        ):
            merged = {
                **prev,
                "tool_calls": [*(prev.get("tool_calls") or []), *tool_calls],
            }
            if m.get("reasoning_content"):
                rc = prev.get("reasoning_content")
                merged["reasoning_content"] = (
                    f"{rc}\n{m['reasoning_content']}" if rc else m["reasoning_content"]
                )
            out[-1] = merged
            continue
        out.append(m)
    return out


def convert_to_messages(req: ResponsesRequest) -> list[dict]:
    """Convert Responses API input to OpenAI chat messages."""
    messages: list[dict[str, Any]] = []
    pending_reasoning: list[str] = []

    def _take_reasoning(msg: dict) -> dict:
        # Reasoning items the client sent back ride on the next assistant turn.
        if pending_reasoning and msg.get("role") == "assistant":
            msg["reasoning_content"] = "\n".join(pending_reasoning)
            pending_reasoning.clear()
        return msg

    if req.instructions:
        messages.append({"role": "system", "content": req.instructions})

    if isinstance(req.input, str):
        messages.append({"role": "user", "content": req.input})
    elif isinstance(req.input, list):
        for item in req.input:
            # Accept both dicts and pydantic ResponseInputText models.
            _get = (
                item.get
                if isinstance(item, dict)
                else (lambda k, d=None: getattr(item, k, d))
            )
            itype = _get("type", "message")
            if itype == "reasoning":
                txt = reasoning_text_of(
                    item.model_dump() if hasattr(item, "model_dump") else dict(item)
                )
                if txt:
                    pending_reasoning.append(txt)
                continue
            if itype not in ("message", "", "function_call", "function_call_output"):
                # web_search_call / mcp_call / custom tool calls become a tool-call pair; reasoning,
                # mcp_list_tools, approvals, compaction, item_reference ... are skipped.
                converted = _input_item_to_messages(
                    item.model_dump() if hasattr(item, "model_dump") else dict(item)
                )
                messages.extend(_take_reasoning(m) for m in converted)
                continue
            # Tool-conversation items: feed a prior tool call + its result back so
            # multi-turn agent loops work. Previously these had no role/content and
            # became empty "user" messages (the call_id/output were dropped).
            if itype == "function_call_output":
                _out = _get("output", "")
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": _get("call_id", "") or "",
                        "content": _out
                        if isinstance(_out, str)
                        else extract_input_text(_out)
                        if isinstance(_out, list)
                        and any(
                            isinstance(p, dict) and p.get("type") in _INPUT_PART_TYPES
                            for p in _out
                        )
                        else json.dumps(_out, ensure_ascii=False),
                    }
                )
                continue
            if itype == "function_call":
                messages.append(
                    _take_reasoning(
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": _get("call_id", "") or _get("id", "") or "",
                                    "type": "function",
                                    "function": {
                                        "name": _get("name", "") or "",
                                        "arguments": _get("arguments", "") or "{}",
                                    },
                                }
                            ],
                        }
                    )
                )
                continue
            role = _get("role", "user") or "user"
            if role == "developer":
                role = "system"
            for folded in fold_history_parts(
                {"role": role, "content": _get("content", "")}
            ):
                folded["content"] = extract_input_text(folded["content"])
                messages.append(_take_reasoning(folded))

    return coalesce_assistant_turns(messages)
