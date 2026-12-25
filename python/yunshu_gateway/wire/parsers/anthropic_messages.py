"""Anthropic Messages ``messages[]`` -> chat-format message dicts (the request side of the Messages wire format).

``convert_messages`` turns text / image / document / tool_use / tool_result / thinking blocks into the dicts every
engine path consumes and stages media files; whatever it staged is unlinked again if a later block fails, and the
caller unlinks the rest with ``unlink_staged`` when the request ends.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import uuid
from typing import TYPE_CHECKING

from fastapi import HTTPException

from yunshu_common.big_text import BODY_MIN, big_characters, decode_base64
from yunshu_engine.paths import stage_media_file

from ... import tool_echo

if TYPE_CHECKING:
    from .anthropic import AnthropicMessage

logger = logging.getLogger(__name__)


def extract_text(content: str | list[dict] | None) -> str:
    """Convert Anthropic content (string or list of blocks) to plain text.

    Handles:
    - Plain string content
    - List of content blocks (text, image, tool_result, etc.)
    - Image blocks are converted to a placeholder description
    - Cache control hints are stripped (routing hints, not content)
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content

    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            parts.append(str(block))
            continue
        block_type = block.get("type", "")

        if block_type == "text":
            parts.append(block.get("text", ""))
            if block.get("citations"):
                parts.append(
                    "[Citations: "
                    + json.dumps(block["citations"], ensure_ascii=False)
                    + "]"
                )

        elif block_type == "image":
            source = block.get("source", {})
            media_type = source.get("media_type", "unknown")
            parts.append(f"[Image: {media_type}]")

        elif block_type == "tool_use":
            tool_name = block.get("name", "unknown")
            tool_input = block.get("input", {})
            parts.append(f"[Tool use: {tool_name}({json.dumps(tool_input)})]")

        elif block_type == "tool_result":
            tool_use_id = block.get("tool_use_id", "unknown")
            inner = block.get("content", "")
            if isinstance(inner, list):
                inner_text = extract_text(inner)
            else:
                inner_text = str(inner) if inner is not None else ""
            parts.append(f"[Tool result {tool_use_id}: {inner_text}]")

        elif block_type == "thinking":
            parts.append(block.get("thinking", ""))

        else:
            clean = {k: v for k, v in block.items() if k != "_yunshu_cache_marker"}
            parts.append(str(clean) + block.get("_yunshu_cache_marker", ""))

    return "\n".join(parts)


async def convert_off_loop(
    messages_input: list[AnthropicMessage],
    has_images: bool = False,
    temp_files: list[str] | None = None,
) -> tuple[list[dict], list[str]]:
    """``convert_messages`` for the event loop: large pictures are decoded and written in a thread."""
    if big_characters([m.content for m in messages_input]) < BODY_MIN:
        return convert_messages(messages_input, has_images, temp_files)
    job = asyncio.ensure_future(
        asyncio.to_thread(convert_messages, messages_input, has_images, temp_files)
    )
    try:
        return await asyncio.shield(job)
    except asyncio.CancelledError:
        # the caller unlinks what was staged: wait until all of it is
        await asyncio.wait([job])
        if temp_files is None and not job.exception():
            unlink_staged(job.result()[1])
        raise


def convert_messages(
    messages_input: list[AnthropicMessage],
    has_images: bool = False,
    temp_files: list[str] | None = None,
) -> tuple[list[dict], list[str]]:
    """Convert, unlinking whatever it staged if a later block fails (see below)."""
    if temp_files is None:
        temp_files = []
    staged_before = len(temp_files)
    try:
        return _convert_impl(messages_input, has_images, temp_files)
    except BaseException:
        unlink_staged(temp_files[staged_before:])
        del temp_files[staged_before:]
        raise


def _convert_impl(
    messages_input: list[AnthropicMessage],
    has_images: bool,
    temp_files: list[str],
) -> tuple[list[dict], list[str]]:
    """Convert Anthropic messages to OpenAI-compatible format.

    Properly handles:
    - tool_use blocks -> assistant messages with tool_calls
    - tool_result blocks -> tool role messages with tool_call_id
    - image blocks -> OpenAI image_url content parts (VLM path)
    - text blocks -> plain text content

    Returns (messages, temp_files) where temp_files tracks any image temp files
    created during conversion.
    """
    if temp_files is None:
        temp_files = []

    # Phase 1: Convert each Anthropic message to intermediate form
    # We need to split assistant messages with tool_use into separate messages:
    # the text part stays as assistant, and each tool_use gets its own entry.
    intermediate: list[dict] = []
    # map tool_use id → function name across turns, so a later tool_result message
    # can carry the originating tool's `name` (templates that key the tool turn on the
    # function name — Hermes/Qwen/Mistral — otherwise render a nameless tool response).
    _tool_id_to_name: dict[str, str] = {}

    for m in messages_input:
        content = m.content
        role = m.role
        _n0 = len(intermediate)
        _thinking_text = ""
        if role == "assistant" and isinstance(content, list):
            content, _thinking_text = split_thinking(content)

        if not isinstance(content, list):
            # Simple string or None content — no block processing needed
            intermediate.append({"role": role, "content": content or ""})
            continue

        # Check for tool_use and tool_result blocks
        has_tool_use = any(
            isinstance(b, dict) and b.get("type") == "tool_use" for b in content
        )
        has_tool_result = any(
            isinstance(b, dict) and b.get("type") == "tool_result" for b in content
        )

        if has_tool_use and role == "assistant":
            # Convert tool_use blocks to OpenAI tool_calls format
            text_parts = []
            tool_calls = []
            for block in content:
                if not isinstance(block, dict):
                    text_parts.append(str(block))
                    continue
                bt = block.get("type", "")
                if bt == "text":
                    text_parts.append(block.get("text", ""))
                elif bt == "tool_use":
                    tool_id = block.get("id", f"toolu_{uuid.uuid4().hex[:24]}")
                    tool_name = block.get("name", "unknown")
                    tool_input = block.get("input", {})
                    if tool_input is None:
                        tool_input = {}
                    _tool_id_to_name[tool_id] = tool_name  # for the tool_result name
                    # json.dumps handles any JSON-serializable input (Anthropic spec
                    # says object, but a list/scalar must still be valid JSON, not str()'s
                    # single-quoted Python repr which downstream arg-parsing can't json.loads).
                    # A call of this server's own is rendered as the model wrote it.
                    _args = tool_echo.restore(tool_id, tool_name, tool_input)
                    if _args is None:
                        try:
                            _args = json.dumps(tool_input)
                        except (TypeError, ValueError):
                            _args = json.dumps({"value": str(tool_input)})
                    tool_calls.append(
                        {
                            "id": tool_id,
                            "type": "function",
                            "function": {
                                "name": tool_name
                                + block.get("_yunshu_cache_marker", ""),
                                "arguments": _args,
                            },
                        }
                    )
                else:
                    text_parts.append(extract_text([block]))

            msg: dict = {"role": "assistant", "content": "\n".join(text_parts).strip()}
            if tool_calls:
                msg["tool_calls"] = tool_calls
            intermediate.append(msg)

        elif has_tool_result and role == "user":
            # Convert each tool_result block to a separate tool role message
            # This is how OpenAI format represents tool results
            for block in content:
                if not isinstance(block, dict):
                    continue
                bt = block.get("type", "")
                if bt == "tool_result":
                    tool_use_id = block.get("tool_use_id", "toolu_unknown")
                    inner = block.get("content", "")
                    _img_blocks: list[dict] = []
                    if isinstance(inner, list):
                        # separate text from image sub-blocks. Text → the tool
                        # message; images → real image_url user messages (via
                        # _convert_image_block) so the VLM actually SEES a tool-returned
                        # screenshot (vision-tool / computer-use agents). Previously every
                        # image was flattened to the literal "[Image: …]" → model blind.
                        _img_blocks = [
                            x
                            for x in inner
                            if isinstance(x, dict) and x.get("type") == "image"
                        ]
                        _text_blocks = [x for x in inner if x not in _img_blocks]
                        # tool search: the client names the tools it loaded. Every declared
                        # tool is in the prompt already (deferred ones too), so naming
                        # them is the whole result; an empty one reads as "nothing found".
                        _refs = [
                            x["tool_name"]
                            for x in _text_blocks
                            if isinstance(x, dict)
                            and x.get("type") == "tool_reference"
                            and x.get("tool_name")
                        ]
                        inner_text = extract_text(
                            [
                                x
                                for x in _text_blocks
                                if not (
                                    isinstance(x, dict)
                                    and x.get("type") == "tool_reference"
                                )
                            ]
                        )
                        if _refs:
                            note = f"Tools loaded: {', '.join(_refs)}"
                            inner_text = "\n".join(t for t in (inner_text, note) if t)
                    else:
                        inner_text = str(inner) if inner is not None else ""
                    _content = inner_text or ("[image result]" if _img_blocks else "")
                    # honor is_error. Anthropic sets it when the tool raised/
                    # failed; the old code dropped it → the model saw a FAILED result as a
                    # success and proceeded (skipped retries, hallucinated on garbage). Mark it.
                    if block.get("is_error"):
                        _content = (
                            f"[tool_error] {_content}"
                            if _content
                            else "[tool_error] (no detail)"
                        )
                    _tmsg = {
                        "role": "tool",
                        "content": _content,
                        "tool_call_id": tool_use_id,
                    }
                    # carry the originating tool's name (id→name map) for templates
                    # that key the tool turn on the function name.
                    _tn = _tool_id_to_name.get(tool_use_id)
                    if _tn:
                        _tmsg["name"] = _tn
                    intermediate.append(_tmsg)
                    # Emit each tool-result image as a real image_url user message so the
                    # VLM picks it up (only when the VLM path is active + temp_files sink).
                    if _img_blocks and has_images and temp_files is not None:
                        for _ib in _img_blocks:
                            try:
                                _convert_image_block(_ib, intermediate, temp_files)
                            except HTTPException:
                                raise
                            except Exception:
                                logger.debug(
                                    "tool_result image conversion failed", exc_info=True
                                )
                elif bt == "text":
                    intermediate.append(
                        {"role": "user", "content": block.get("text", "")}
                    )
                elif bt == "image" and has_images:
                    # Handle image blocks in VLM path
                    _convert_image_block(block, intermediate, temp_files)
                else:
                    text = extract_text([block])
                    if text:
                        intermediate.append({"role": "user", "content": text})

        elif has_images:
            # VLM path: preserve image blocks as OpenAI-style content parts
            converted_parts = []
            for block in content:
                if not isinstance(block, dict):
                    converted_parts.append({"type": "text", "text": str(block)})
                    continue
                bt = block.get("type", "")
                if bt == "text":
                    converted_parts.append(
                        {"type": "text", "text": block.get("text", "")}
                    )
                elif bt == "image":
                    source = block.get("source", {})
                    media_type = source.get("media_type", "unknown")
                    source_type = source.get("type", "")
                    data = source.get("data")
                    if data and source_type == "base64":
                        try:
                            raw = decode_base64(data)
                        except Exception:
                            logger.debug(
                                "base64 decode failed, trying with padding",
                                exc_info=True,
                            )
                            raw = decode_base64(data + "==")
                        ext_map = {
                            "image/png": "png",
                            "image/jpeg": "jpg",
                            "image/gif": "gif",
                            "image/webp": "webp",
                        }
                        ext = ext_map.get(media_type, "png")
                        # delete=False is intentional — file must outlive function for
                        # downstream image inference; cleanup via temp_files registry.
                        tmp = stage_media_file(f".{ext}")
                        try:
                            tmp.write(raw)
                            tmp.close()
                        except Exception:
                            tmp.close()
                            import os as _os

                            with contextlib.suppress(OSError):
                                _os.unlink(tmp.name)
                            raise
                        temp_files.append(tmp.name)
                        converted_parts.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": f"file://{tmp.name}"},
                            }
                        )
                    elif source_type == "url" and source.get("url"):
                        # Anthropic url source: scheme-validate before pass-through
                        # to prevent SSRF (mirror the check in chat.py).
                        _src_url = source["url"]
                        from ..image_url import is_safe_image_url

                        if not is_safe_image_url(_src_url):
                            raise HTTPException(
                                status_code=400,
                                detail=f"Image URL blocked by SSRF protection: '{_src_url[:80]}'",
                            )
                        converted_parts.append(
                            {"type": "image_url", "image_url": {"url": _src_url}}
                        )
                    else:
                        converted_parts.append(
                            {"type": "text", "text": f"[Image: {media_type}]"}
                        )
                else:
                    text = extract_text([block])
                    converted_parts.append({"type": "text", "text": text})
                if block.get("_yunshu_cache_marker") and converted_parts:
                    converted_parts[-1]["_yunshu_cache_marker"] = block[
                        "_yunshu_cache_marker"
                    ]
            intermediate.append({"role": role, "content": converted_parts})

        else:
            # Standard content: flatten to text
            content_text = extract_text(content)
            intermediate.append({"role": role, "content": content_text})

        # Earlier reasoning goes back as ``reasoning_content`` (the field chat templates
        # read), not as visible text: Claude Code and the SDKs send thinking blocks back
        # verbatim, and flattening them into the reply confused the model and re-billed them.
        if _thinking_text and len(intermediate) > _n0:
            intermediate[_n0]["reasoning_content"] = _thinking_text

    return intermediate, temp_files


def split_thinking(content: list) -> tuple[list, str]:
    """Separate ``thinking`` blocks (and drop ``redacted_thinking``) from an assistant turn."""
    keep: list = []
    think: list[str] = []
    for b in content:
        t = b.get("type") if isinstance(b, dict) else None
        if t == "thinking":
            if b.get("thinking"):
                think.append(b["thinking"])
            else:
                from ...reasoning_token import unseal_reasoning

                restored = unseal_reasoning(b.get("signature"))
                if restored:
                    think.append(restored)
        elif t != "redacted_thinking":
            keep.append(b)
    return keep, "\n".join(think)


def _convert_image_block(
    block: dict, intermediate: list[dict], temp_files: list[str]
) -> None:
    """Convert an Anthropic image block and append to intermediate messages."""
    source = block.get("source", {})
    media_type = source.get("media_type", "unknown")
    source_type = source.get("type", "")
    data = source.get("data")
    if data and source_type == "base64":
        try:
            raw = decode_base64(data)
        except Exception:
            raw = decode_base64(data + "==")
        ext_map = {
            "image/png": "png",
            "image/jpeg": "jpg",
            "image/gif": "gif",
            "image/webp": "webp",
        }
        ext = ext_map.get(media_type, "png")
        # delete=False is intentional — file must outlive function for downstream
        # image inference; cleanup via temp_files registry.
        tmp = stage_media_file(f".{ext}")
        try:
            tmp.write(raw)
            tmp.close()
        except Exception:
            tmp.close()
            import os as _os

            with contextlib.suppress(OSError):
                _os.unlink(tmp.name)
            raise
        temp_files.append(tmp.name)
        intermediate.append(
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"file://{tmp.name}"}}
                ],
            }
        )
    elif source_type == "url" and source.get("url"):
        # Anthropic url source: scheme-validate before pass-through (SSRF).
        _src_url = source["url"]
        from ..image_url import is_safe_image_url

        if not is_safe_image_url(_src_url):
            raise HTTPException(
                status_code=400,
                detail=f"Image URL blocked by SSRF protection: '{_src_url[:80]}'",
            )
        intermediate.append(
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": _src_url}}],
            }
        )
    else:
        intermediate.append({"role": "user", "content": f"[Image: {media_type}]"})


def inline_staged(messages: list[dict], staged: list[str]) -> list[dict]:
    """``messages`` with the pictures ``convert_messages`` staged as data URLs, for a request over the
    HTTP API: it refuses every ``file://`` URL. Only the files in ``staged`` are read."""
    import base64
    import mimetypes

    ours = {f"file://{path}": path for path in staged}

    def inline(part: dict) -> dict:
        image = part.get("image_url") if isinstance(part, dict) else None
        path = ours.get(image.get("url", "")) if isinstance(image, dict) else None
        if image is None or path is None:
            return part
        mime = mimetypes.guess_type(path)[0] or "image/png"
        with open(path, "rb") as fh:
            data = base64.b64encode(fh.read()).decode()
        return {**part, "image_url": {**image, "url": f"data:{mime};base64,{data}"}}

    return [
        {**m, "content": [inline(p) for p in m["content"]]}
        if isinstance(m.get("content"), list)
        else m
        for m in messages
    ]


def unlink_staged(paths: list[str]) -> None:
    for path in paths:
        with contextlib.suppress(OSError):
            os.unlink(path)
