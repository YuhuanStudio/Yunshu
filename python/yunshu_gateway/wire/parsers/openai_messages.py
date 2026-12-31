"""OpenAI chat request messages: the pydantic message / tool schemas and the conversion of a message list into the engine's dict form.

Moved out of ``routers/chat.py`` unchanged (``_extract_messages`` / ``_normalize_image_part`` are public here); the chat,
completions and tokenize routes and ``wire/parsers`` import them from this module.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from ..request import RequestError


class TextContent(BaseModel):
    type: str = "text"
    text: str
    prompt_cache_breakpoint: dict | None = None


class ImageURL(BaseModel):
    url: str
    # OpenAI resolution hint (low/high/auto). Accepted for compatibility; the actual
    # pixel budget follows the VLM processor's own config (mlx-vlm max_pixels), so this
    # is advisory — not silently rejected, but not a hard resolution override.
    detail: str | None = None


class ImageContent(BaseModel):
    type: str = "image_url"
    image_url: ImageURL


ContentPart = TextContent | ImageContent | dict


class ToolCallFunction(BaseModel):
    """Function call within a tool_call."""

    name: str
    arguments: str = "{}"

    @field_validator("arguments", mode="before")
    @classmethod
    def normalize_empty_arguments(cls, value):
        if isinstance(value, (dict, list)):  # already typed: encode, never decode
            return json.dumps(value, ensure_ascii=False)
        return "{}" if value is None or value == "" else value


class ToolCall(BaseModel):
    """OpenAI tool_call structure in assistant messages."""

    id: str = ""
    type: str = "function"
    function: ToolCallFunction = ToolCallFunction(name="")


class ChatMessage(BaseModel):
    role: str
    content: str | list[ContentPart] | None = None
    # Tool call fields for multi-turn conversations (OpenAI spec)
    tool_calls: list[ToolCall] | None = None  # assistant messages with tool calls
    tool_call_id: str | None = None  # tool role messages (result of a tool call)
    name: str | None = None  # tool role messages (function name)
    reasoning_content: str | None = None
    reasoning: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _compat_message(cls, data):
        from ...chat_tool_compat import fold_message

        return fold_message(data)

    @model_validator(mode="after")
    def validate_message(self):
        _VALID_ROLES = {"system", "user", "assistant", "tool", "function", "developer"}
        if self.role not in _VALID_ROLES:
            raise ValueError(
                f"messages: invalid role '{self.role}'. Must be one of: {', '.join(sorted(_VALID_ROLES))}"
            )
        # Tool role messages must have tool_call_id
        if self.role == "tool" and not self.tool_call_id:
            raise ValueError("messages: tool role messages must have 'tool_call_id'")
        for part in self.content if isinstance(self.content, list) else ():
            kind = part.get("type") if isinstance(part, dict) else part.type
            if kind not in CONTENT_PART_TYPES:
                raise ValueError(
                    f"messages: invalid content part type {kind!r}. Supported values are: "
                    f"{', '.join(repr(t) for t in CONTENT_PART_TYPES)}"
                )
        # For user/system/developer roles, reject explicitly-empty content
        # (empty string or empty list). None is permitted because downstream
        # extraction normalizes it to an empty string; only explicit empty
        # content is a malformed request.
        if self.role in ("user", "system", "developer"):
            if isinstance(self.content, list) and len(self.content) == 0:
                raise ValueError(
                    f"messages: {self.role} message content list cannot be empty"
                )
        return self


class ToolFunction(BaseModel):
    name: str
    description: str | None = None
    parameters: dict | None = None


class ToolDefinition(BaseModel):
    custom: dict | None = Field(default=None, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def _compat_tool(cls, data):
        from ...chat_tool_compat import fold_tool

        return fold_tool(data)

    type: str = "function"
    function: ToolFunction


class ToolChoiceFunction(BaseModel):
    """tool_choice = {"type": "function", "function": {"name": "..."}}"."""

    type: str = "function"
    function: ToolFunction


class StreamOptions(BaseModel):
    """OpenAI stream_options parameter."""

    include_usage: bool = False
    continuous_usage_stats: bool = False


#: The content part types a message may carry. The engine reads ``text``, the image, audio and video ones;
#: ``file`` parts are ingested before it. Anything else would be left out of the prompt without a word.
CONTENT_PART_TYPES = (
    "text",
    "input_text",
    "output_text",
    "refusal",
    "file",
    "image_url",
    "image",
    "image_data",
    "input_image",
    "input_audio",
    "audio_url",
    "video_url",
    "video_file",
    "input_video",
    "video",
)


def video_url_of(part: dict) -> str:
    """The clip of an ``input_video`` / ``video`` / ``video_url`` part (vLLM's and mlx-vlm's spellings)."""
    video = part.get("video_url") or part.get("video") or part.get("url")
    url = video.get("url") if isinstance(video, dict) else video
    if not isinstance(url, str) or not url:
        raise RequestError(f"{part.get('type')} content part has no video url or data")
    return url


def normalize_content_part(part: dict) -> dict:
    """One content part in the shape the engine reads: other APIs' text and media spellings become
    ``text``, ``image_url`` and ``video_url``."""
    if not isinstance(part, dict):
        return part
    kind = part.get("type")
    if kind in ("input_text", "output_text"):
        return {**part, "type": "text"}
    if kind == "refusal":
        return {"type": "text", "text": part.get("refusal", "")}
    if kind in ("input_video", "video") or (
        kind == "video_url" and isinstance(part.get("video_url"), str)
    ):
        return {"type": "video_url", "video_url": {"url": video_url_of(part)}}
    if kind == "input_image":
        return normalize_image_part({**part, "type": "image"})
    return normalize_image_part(part)


def normalize_image_part(part: dict) -> dict:
    """Normalize OpenAI image content parts to the canonical ``image_url`` shape.

    The gateway accepts three image content types
    (image_url / image / image_data) and routes any of them to the VLM vision
    path, but the engine's _extract_images / _build_vlm_messages handle ONLY
    ``image_url``. So an ``image`` or ``image_data`` part passed messages_have_images()
    (→ routed to the VLM) but was then silently dropped → the model answered
    about an image it never saw (hallucination, the same failure class fixed for
    the file:// branch). Convert the other two types here so the engine sees a
    consistent format.
    """
    if not isinstance(part, dict):
        return part
    # The OpenAI BARE-STRING image_url variant
    # ({"type":"image_url","image_url":"https://…"}) is valid, but the engine's
    # _extract_images does part["image_url"].get("url") → AttributeError → 500 on a
    # str. An earlier fix coerced this only in _check_has_media (the SSRF pre-check), NOT here
    # on the path that feeds the engine, so the inference path still 500'd. Coerce the
    # bare string to the canonical {"url": …} object so the engine sees one shape.
    if part.get("type") == "image_url" and isinstance(part.get("image_url"), str):
        return {"type": "image_url", "image_url": {"url": part["image_url"]}}
    if part.get("type") not in ("image", "image_data"):
        return part
    url = part.get("url", "")
    iu = part.get("image_url")
    if not url and isinstance(iu, dict):
        url = iu.get("url", "")
    elif not url and isinstance(iu, str):
        url = iu
    if not url:
        url = part.get("data", "")
    if not url:
        # An image/image_data part with NO usable url/image_url/data was
        # still routed to the VLM (it has an image type, so messages_have_images → True), then
        # silently dropped by _extract_images (which only matches image_url) → the
        # model hallucinates / image order shifts. Fail loud instead (mirrors the
        # fail-loud invariant for unloadable media).
        raise RequestError(f"{part.get('type')} content part has no image url or data")
    # A bare base64 blob (no scheme) → wrap as a data URL the loader can decode.
    if not url.lower().startswith(("data:", "http://", "https://", "file://")):
        url = "data:image/png;base64," + url
    return {"type": "image_url", "image_url": {"url": url}}


def extract_messages(msgs: list[ChatMessage]) -> list[dict]:
    """Convert ChatMessage objects to dicts, preserving multimodal content.

    Conversions:
    - String content -> {"role": ..., "content": "..."}
    - List content with image_url -> {"role": ..., "content": [{type: "text", ...}, {type: "image_url", ...}]}
    - Tool call fields (tool_calls, tool_call_id, name) preserved for multi-turn conversations
    """
    result = []
    for msg in msgs:
        d: dict[str, Any] = {"role": msg.role}
        if isinstance(msg.content, str):
            d["content"] = msg.content
        elif msg.content is None:
            d["content"] = ""
        elif isinstance(msg.content, list):
            parts = []
            for part in msg.content:
                if isinstance(part, dict):
                    parts.append(normalize_content_part(part))
                elif hasattr(part, "model_dump"):
                    parts.append(normalize_content_part(part.model_dump()))
                elif isinstance(part, TextContent):
                    parts.append({"type": "text", "text": part.text})
                elif isinstance(part, ImageContent):
                    parts.append(
                        {"type": "image_url", "image_url": {"url": part.image_url.url}}
                    )
                else:
                    parts.append({"type": "text", "text": str(part)})
            # Collapse text-only content lists to a plain string so
            # downstream chat-template apply doesn't render `[{...}]` as
            # Python-repr text. Multi-modal (any image_url part) keeps the
            # list form so Engine sees the structure intact.
            _has_non_text = any(
                isinstance(p, dict) and p.get("type") not in (None, "text")
                for p in parts
            )
            _has_cache_marker = any(
                p.get("prompt_cache_breakpoint") for p in parts if isinstance(p, dict)
            )
            if parts and not _has_non_text and not _has_cache_marker:
                d["content"] = "\n".join(
                    p.get("text", "") for p in parts if isinstance(p, dict)
                )
            else:
                d["content"] = parts
        else:
            d["content"] = str(msg.content)
        # Preserve tool call fields for multi-turn conversations (OpenAI spec)
        if msg.tool_calls is not None:
            d["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ]
        if msg.tool_call_id is not None:
            d["tool_call_id"] = msg.tool_call_id
        if msg.name is not None:
            d["name"] = msg.name
        if msg.role == "assistant":
            reasoning = (
                msg.reasoning_content
                if msg.reasoning_content is not None
                else msg.reasoning
            )
            if reasoning is not None:
                d["reasoning_content"] = reasoning
        result.append(d)
    return result
