"""MCP (Model Context Protocol) gateway router.

Yunshu as an MCP server: ``POST /v1/mcp`` (streamable HTTP, and the replies of the older HTTP+SSE transport
opened on ``/v1/mcp/sse``), protocol versions ``2024-11-05`` to ``2026-07-28``; the transport rules are in
:mod:`yunshu_gateway.mcp_protocol`. The ``/mcp/client`` routes report the servers Yunshu connects to itself.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

from yunshu_engine.version import yunshu_version
from yunshu_gateway import mcp_media
from yunshu_gateway import mcp_protocol as protocol
from yunshu_gateway.media_service import PictureError, draw
from yunshu_gateway.middleware.host_guard import origin_ok
from yunshu_gateway.routers._api_common import load_media_engine
from yunshu_gateway.streaming import run_with_disconnect_guard

if TYPE_CHECKING:
    from ..registry import EngineRegistry

logger = logging.getLogger(__name__)
MCP_MAX_TOKENS = 8192  # an MCP tool call is not a bulk generation route

router = APIRouter(tags=["mcp"])
# set around one tools/call so the generate tool's engine call is cancelled when the client disconnects
_cancel_event: ContextVar[threading.Event | None] = ContextVar(
    "mcp_cancel_event", default=None
)

_SESSIONS = protocol.Sessions()
_IN_FLIGHT = protocol.InFlight()
_QUICK_S = (
    0.5  # a call done within this is answered as plain JSON, with a real HTTP status
)
_PROGRESS_S = 5.0

# ── Safety limits ──

# Maximum size of a single tool result text (bytes). Larger results are truncated.
_MAX_TOOL_RESULT_BYTES = 1_000_000  # 1 MB


def _truncate_tool_result(text: str, max_bytes: int = _MAX_TOOL_RESULT_BYTES) -> str:
    """Truncate tool result text if it exceeds max_bytes when UTF-8 encoded."""
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text
    truncated = encoded[:max_bytes].decode("utf-8", errors="replace")
    return truncated + f"\n... [truncated, {len(encoded)} bytes total]"


# Images and speech are returned whole or not at all (cut base64 does not decode).
_MAX_MEDIA_BYTES = 32 * 1024 * 1024


def _media_too_large(data: bytes, what: str, req_id: int | str | None) -> dict | None:
    if len(data) <= _MAX_MEDIA_BYTES:
        return None
    message = (
        f"The {what} is {len(data)} bytes, over the {_MAX_MEDIA_BYTES} a tool result holds; "
        "ask for a smaller image or shorter text."
    )
    return _rpc_response(
        {"content": [{"type": "text", "text": message}], "isError": True}, req_id
    )


# ── MCP Data Model (Phase 3) ──


@dataclass
class MCPTool:
    """A single tool advertised by the MCP server.

    Attributes:
        name: Tool identifier (unique within the server).
        description: Human-readable description of what the tool does.
        input_schema: JSON Schema dict describing the tool's input parameters.
    """

    name: str
    description: str
    input_schema: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Serialize to MCP tool definition format."""
        result: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
        }
        if self.input_schema:
            result["inputSchema"] = self.input_schema
        else:
            result["inputSchema"] = {"type": "object", "properties": {}}
        return result


@dataclass
class MCPServerConfig:
    """Configuration for the MCP server identity.

    Attributes:
        server_name: Name reported in the initialize response.
        version: Version string reported in the initialize response.
        tools: List of tools registered with this server.
    """

    server_name: str = "yunshu"
    version: str = field(default_factory=yunshu_version)
    tools: list[MCPTool] = field(default_factory=list)


# ── JSON-RPC 2.0 ──


class JSONRPCRequest(BaseModel):
    jsonrpc: str = "2.0"
    method: str
    params: dict | None = None
    id: int | str | None = None


class JSONRPCError:
    PARSE_ERROR = -32700
    INVALID_REQUEST = -32600
    METHOD_NOT_FOUND = -32601
    INVALID_PARAMS = -32602
    INTERNAL_ERROR = -32603


def _rpc_response(result: Any, req_id: int | str | None) -> dict:
    return {"jsonrpc": "2.0", "result": result, "id": req_id}


def _rpc_error(code: int, message: str, req_id: int | str | None = None) -> dict:
    return {"jsonrpc": "2.0", "error": {"code": code, "message": message}, "id": req_id}


# ── MCP Methods ──


_CAPABILITIES = {
    "tools": {"listChanged": False},
    "resources": {"subscribe": False, "listChanged": False},
    "prompts": {"listChanged": False},
}


def _server_info() -> dict:
    return {"name": "yunshu", "version": yunshu_version()}


async def _handle_initialize(params: dict | None, req_id: int | str | None) -> dict:
    """MCP initialize — version negotiation and server capabilities."""
    requested = params.get("protocolVersion") if isinstance(params, dict) else None
    return _rpc_response(
        {
            "protocolVersion": protocol.handshake_version(requested),
            "capabilities": _CAPABILITIES,
            "serverInfo": _server_info(),
        },
        req_id,
    )


async def _handle_discover(params: dict | None, req_id: int | str | None) -> dict:
    """``server/discover`` of 2026-07-28."""
    return _rpc_response(
        {
            "supportedVersions": list(protocol.ALL_VERSIONS),
            "capabilities": _CAPABILITIES,
        },
        req_id,
    )


async def _handle_templates_list(params: dict | None, req_id: int | str | None) -> dict:
    return _rpc_response({"resourceTemplates": []}, req_id)


# every tool makes new content and changes nothing: not on this machine, not outside it
_ANNOTATIONS = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": False,
    "openWorldHint": False,
}
# only the text tool has structured content: clients show it to their model in place of the content blocks,
# which would lose an image or a sound
_GENERATE_OUTPUT = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "finish_reason": {"type": "string"},
        "prompt_tokens": {"type": "integer"},
        "completion_tokens": {"type": "integer"},
    },
    "required": ["text"],
}


async def _handle_tools_list(params: dict | None, req_id: int | str | None) -> dict:
    """List available tools."""
    tools = [
        {
            "name": "generate",
            "title": "Generate text",
            "description": "Generate text with a model served by this machine.",
            "annotations": _ANNOTATIONS,
            "outputSchema": _GENERATE_OUTPUT,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model": {
                        "type": "string",
                        "description": "A served model. Omitted: the server's default.",
                    },
                    "messages": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "role": {
                                    "type": "string",
                                    "enum": ["system", "user", "assistant"],
                                },
                                "content": {"type": "string"},
                            },
                            "required": ["role", "content"],
                        },
                    },
                    "max_tokens": {"type": "integer", "default": 512},
                    "temperature": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 2,
                        "description": "Omitted: the model's generation_config value, else 1.0.",
                    },
                    # the ranges are the ones the request model declares; a value outside them is an
                    # INVALID_PARAMS error naming the field. ``top_k`` has no lower bound because a
                    # negative one is the vLLM / llama.cpp spelling of "disabled" and reads as 0.
                    "top_p": {"type": "number", "minimum": 0, "maximum": 1},
                    "top_k": {"type": "integer"},
                    "min_p": {"type": "number", "minimum": 0, "maximum": 1},
                    "repetition_penalty": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 2,
                    },
                    "frequency_penalty": {
                        "type": "number",
                        "minimum": -2,
                        "maximum": 2,
                    },
                    "presence_penalty": {"type": "number", "minimum": -2, "maximum": 2},
                    "enable_thinking": {"type": "boolean"},
                    "seed": {"type": "integer"},
                    "stop": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["messages"],
            },
        },
        {
            "name": "synthesize_speech",
            "title": "Speak text",
            "description": "Convert text to speech audio.",
            "annotations": _ANNOTATIONS,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Text to synthesize"},
                    # advertised default must match the tool's actual default
                    # (args.get("voice","alloy")); the prior "A cheerful female voice"
                    # over-advertised a default the tool never used.
                    "voice": {"type": "string", "default": "alloy"},
                },
                "required": ["text"],
            },
        },
        {
            "name": "generate_image",
            "title": "Generate an image",
            "description": "Generate an image from a text prompt.",
            "annotations": _ANNOTATIONS,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Image description"},
                    "width": {"type": "integer", "default": 512},
                    "height": {"type": "integer", "default": 512},
                },
                "required": ["prompt"],
            },
        },
    ]
    tools += [{**t, "annotations": _ANNOTATIONS} for t in mcp_media.TOOLS]

    return _rpc_response({"tools": tools}, req_id)


async def _handle_tools_call(
    registry: EngineRegistry, params: dict | None, req_id: int | str | None
) -> dict:
    """Execute a tool call."""
    if params is None:
        return _rpc_error(JSONRPCError.INVALID_PARAMS, "Missing params", req_id)

    tool_name = params.get("name", "")
    arguments = params.get("arguments")
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        return _rpc_error(
            JSONRPCError.INVALID_PARAMS, "'arguments' must be an object", req_id
        )

    if tool_name == "generate":
        return await _tool_generate(registry, arguments, req_id)
    elif tool_name == "synthesize_speech":
        return await _tool_synthesize_speech(registry, arguments, req_id)
    elif tool_name == "generate_image":
        return await _tool_generate_image(registry, arguments, req_id)
    elif tool_name in mcp_media.HANDLERS:
        try:
            content = await mcp_media.HANDLERS[tool_name](registry, arguments)
        except mcp_media.ArgumentError as e:
            return _rpc_error(JSONRPCError.INVALID_PARAMS, str(e), req_id)
        except mcp_media.ToolError as e:
            return _rpc_response(
                {"content": [{"type": "text", "text": str(e)}], "isError": True},
                req_id,
            )
        for block in content:
            if block.get("data") and len(block["data"]) > _MAX_MEDIA_BYTES * 4 // 3:
                return _rpc_response(
                    {
                        "content": [
                            {"type": "text", "text": "the result is too large"}
                        ],
                        "isError": True,
                    },
                    req_id,
                )
        return _rpc_response({"content": content, "isError": False}, req_id)
    else:
        return _rpc_error(
            JSONRPCError.INVALID_PARAMS, f"Unknown tool: {tool_name}", req_id
        )


async def _tool_generate(
    registry: EngineRegistry, args: dict, req_id: int | str | None
) -> dict:
    """Execute LLM generation tool."""

    model = args.get("model", "")
    messages = args.get("messages", [])
    max_tokens = args.get("max_tokens", 512)
    if (
        isinstance(max_tokens, bool)
        or not isinstance(max_tokens, int)
        or max_tokens < 1
    ):
        max_tokens = 512
    max_tokens = min(max_tokens, MCP_MAX_TOKENS)
    from ..sampling_defaults import fill_sampling, model_path_for
    from ..wire.parsers.sampled import SAMPLING_KEYS
    from ..wire.parsers.sampled import parse as parse_sampled
    from ..wire.request import to_engine_kwargs
    from ..wire.sampling_bounds import SamplingRefusedError, check
    from ..x_yunshu import account_tokens, reserve_quota

    # the caller's values are judged before the model's own defaults fill the gaps: an impossible
    # value is a refused call naming the field, never a value spent inside a generation step
    asked = {f: args.get(f) for f in SAMPLING_KEYS}
    try:
        asked = check(asked)
    except SamplingRefusedError as refused:
        return _rpc_error(JSONRPCError.INVALID_PARAMS, str(refused), req_id)
    _smp: dict[str, Any] = {f: asked.get(f) for f in SAMPLING_KEYS}
    fill_sampling(_smp, model_path_for(registry, model))
    enable_thinking = args.get("enable_thinking")
    seed = args.get("seed")
    stop = args.get("stop")
    creq = parse_sampled(
        _smp,
        max_tokens=max_tokens,
        enable_thinking=enable_thinking,
        seed=seed,
        stop=stop,
    )

    try:
        # Resolve the requested model without silently substituting the default on a load error.
        # The omitted model selects the default; all authenticated keys share the same model set.
        if model:
            try:
                engine = await registry.get_engine_for_model(model)
            except KeyError:
                return _rpc_error(
                    JSONRPCError.INVALID_PARAMS,
                    f"Model '{model}' not found or not loaded",
                    req_id,
                )
            # Any other failure (load/OOM) propagates to the outer handler as an
            # isError result — NOT a silent fallback to a different model.
        else:
            engine = registry.get_engine()

        if engine is None:
            return _rpc_error(
                JSONRPCError.INTERNAL_ERROR, "No engine available", req_id
            )

        reserve_quota(max_tokens)  # the key's daily tokens, as on the chat route
        state = await engine.generate(
            prompt=messages,
            **to_engine_kwargs(creq, cancel_event=_cancel_event.get()),
        )
        account_tokens(
            state.get("prompt_tokens") or 0, state.get("completion_tokens") or 0
        )
        text = state.get("text", "")

        text = _truncate_tool_result(text)
        content = [{"type": "text", "text": text}]
        structured: dict[str, Any] = {"text": text}
        for key in ("finish_reason", "prompt_tokens", "completion_tokens"):
            if state.get(key) is not None:
                structured[key] = state[key]
        if state.get("finish_reason") == "length":
            note = f"[cut off at max_tokens={max_tokens}; ask for more to get the rest]"
            content.append({"type": "text", "text": note})

        return _rpc_response(
            {"content": content, "structuredContent": structured, "isError": False},
            req_id,
        )

    except HTTPException as e:  # the key has no room: say so
        return _rpc_response(
            {"content": [{"type": "text", "text": str(e.detail)}], "isError": True},
            req_id,
        )
    except Exception as e:
        logger.error(f"MCP generate error: {e}", exc_info=True)
        return _rpc_response(
            {
                "content": [{"type": "text", "text": "Error: generation failed"}],
                "isError": True,
            },
            req_id,
        )


async def _tool_synthesize_speech(
    registry: EngineRegistry, args: dict, req_id: int | str | None
) -> dict:
    """Execute TTS tool via TTSEngine."""
    text = args.get("text", "")
    if not text:
        return _rpc_error(
            JSONRPCError.INVALID_PARAMS, "Missing 'text' parameter", req_id
        )

    manager = registry.model_manager
    if manager is None:
        return _rpc_response(
            {
                "content": [
                    {"type": "text", "text": "No model manager available for TTS"}
                ],
                "isError": True,
            },
            req_id,
        )

    try:
        from yunshu_engine.tts_engine import TTSEngine

        tts_engine = None
        for entry in manager.list_entries():
            if entry.is_loaded and isinstance(
                getattr(entry, "engine", None), TTSEngine
            ):
                tts_engine = entry.engine
                break

        if tts_engine is None and (name := mcp_media.model_of_kind(registry, "TTS")):
            loaded = await load_media_engine(manager, name)
            tts_engine = loaded if isinstance(loaded, TTSEngine) else None
        if tts_engine is None:
            return _rpc_response(
                {
                    "content": [{"type": "text", "text": "No TTS engine loaded"}],
                    "isError": True,
                },
                req_id,
            )

        import base64

        voice = args.get("voice", "alloy")
        wav_bytes = await tts_engine.synthesize(text=text, voice=voice)
        if refused := _media_too_large(wav_bytes, "audio", req_id):
            return refused
        audio_data = base64.b64encode(wav_bytes).decode("ascii")

        return _rpc_response(
            {
                "content": [
                    {"type": "text", "text": f"Generated speech for: {text[:50]}..."},
                    {"type": "audio", "data": audio_data, "mimeType": "audio/wav"},
                ],
                "isError": False,
            },
            req_id,
        )
    except Exception as e:
        logger.debug(f"TTS tool error: {e}", exc_info=True)
        return _rpc_response(
            {
                "content": [
                    {"type": "text", "text": "TTS error: speech synthesis failed"}
                ],
                "isError": True,
            },
            req_id,
        )


async def _tool_generate_image(
    registry: EngineRegistry, args: dict, req_id: int | str | None
) -> dict:
    """Execute image generation tool via ImageGenEngine."""
    prompt = args.get("prompt", "")
    if not prompt:
        return _rpc_error(
            JSONRPCError.INVALID_PARAMS, "Missing 'prompt' parameter", req_id
        )

    try:
        # honor the ADVERTISED width/height integer params (the inputSchema
        # declares width/height, default 512). The tool previously read an unadvertised
        # `size` "WxH" string and IGNORED width/height entirely, so a spec-conformant
        # client sending {"width":512,"height":512} silently always got 1024x1024. Read
        # width/height first; accept a `size` string only as a backward-compat fallback
        # for whichever dimension was not given; default 512 to match the schema.
        width = args.get("width")
        height = args.get("height")
        if width is None or height is None:
            size = args.get("size")
            if size:
                try:
                    _w, _h = str(size).lower().split("x")
                    width = int(_w) if width is None else width
                    height = int(_h) if height is None else height
                except (ValueError, AttributeError):
                    pass
        try:
            width = int(width) if width is not None else 512
            height = int(height) if height is not None else 512
        except (ValueError, TypeError):
            width, height = 512, 512

        try:
            png_bytes = (
                await draw(
                    registry,
                    prompt=prompt,
                    width=width,
                    height=height,
                    model=args.get("model"),
                    steps=args.get("num_inference_steps"),
                    seed=args.get("seed"),
                )
            ).png
        except PictureError as e:
            return _rpc_response(
                {"content": [{"type": "text", "text": e.message}], "isError": True},
                req_id,
            )

        import base64

        if refused := _media_too_large(png_bytes, "image", req_id):
            return refused
        image_data = base64.b64encode(png_bytes).decode("ascii")
        return _rpc_response(
            {
                "content": [
                    {"type": "image", "data": image_data, "mimeType": "image/png"},
                    {
                        "type": "text",
                        "text": f"Generated {width}x{height} image for: {prompt[:50]}...",
                    },
                ],
                "isError": False,
            },
            req_id,
        )
    except Exception as e:
        logger.debug(f"image generation tool error: {e}", exc_info=True)
        return _rpc_response(
            {
                "content": [
                    {
                        "type": "text",
                        "text": "Image generation error: image generation failed",
                    }
                ],
                "isError": True,
            },
            req_id,
        )


async def _handle_resources_list(
    registry: EngineRegistry, params: dict | None, req_id: int | str | None
) -> dict:
    """List available resources."""

    resources = []
    manager = registry.model_manager
    if manager:
        for model_info in manager.list_models():
            resources.append(
                {
                    "uri": f"yunshu://models/{model_info['id']}",
                    "name": model_info["id"],
                    "description": f"{model_info['type']} model ({model_info['size_gb']:.1f} GB)",
                    "mimeType": "application/json",
                }
            )

    return _rpc_response({"resources": resources}, req_id)


async def _handle_resources_read(
    registry: EngineRegistry, params: dict | None, req_id: int | str | None
) -> dict:
    """Read a specific resource."""
    if params is None or "uri" not in params:
        return _rpc_error(JSONRPCError.INVALID_PARAMS, "Missing uri", req_id)

    uri = params["uri"]

    if uri.startswith("yunshu://models/"):
        model_id = uri.replace("yunshu://models/", "")

        manager = registry.model_manager
        if manager:
            models = {m["id"]: m for m in manager.list_models()}
            if model_id in models:
                return _rpc_response(
                    {
                        "contents": [
                            {
                                "uri": uri,
                                "mimeType": "application/json",
                                "text": json.dumps(models[model_id]),
                            }
                        ],
                    },
                    req_id,
                )

    return _rpc_error(JSONRPCError.INVALID_PARAMS, f"Resource not found: {uri}", req_id)


async def _handle_prompts_list(params: dict | None, req_id: int | str | None) -> dict:
    """List available prompts. Built from _PROMPTS (single source of truth) so it
    can never diverge from what prompts/get actually serves."""
    prompts = [
        {
            "name": name,
            "description": spec["description"],
            "arguments": spec["arguments"],
        }
        for name, spec in _PROMPTS.items()
    ]
    return _rpc_response({"prompts": prompts}, req_id)


# ── Method dispatch ──


async def _noop_handler(params, req_id):
    return _rpc_response({}, req_id)


_METHODS: dict[str, Any] = {
    "initialize": _handle_initialize,
    "notifications/initialized": _noop_handler,
    "tools/list": _handle_tools_list,
    "tools/call": _handle_tools_call,
    "resources/list": _handle_resources_list,
    "resources/read": _handle_resources_read,
    "prompts/list": _handle_prompts_list,
    "resources/templates/list": _handle_templates_list,
    "server/discover": _handle_discover,
    "ping": _noop_handler,
}
# the handlers that read engines / models take the registry first (the route reads it from app.state)
_REGISTRY_METHODS = frozenset(
    {_handle_tools_call, _handle_resources_list, _handle_resources_read}
)


# ── Built-in prompts ──

_PROMPTS: dict[str, dict[str, Any]] = {
    "summarize": {
        "description": "Summarize the given text",
        "template": "Please summarize the following text concisely:\n\n{text}",
        "arguments": [
            {"name": "text", "description": "Text to summarize", "required": True},
        ],
    },
    "translate": {
        "description": "Translate text between languages",
        "template": "Translate the following text to {target_language}:\n\n{text}",
        "arguments": [
            {"name": "text", "description": "Text to translate", "required": True},
            {
                "name": "target_language",
                "description": "Target language",
                "required": True,
            },
        ],
    },
    "code_review": {
        "description": "Review code for bugs, style issues, and improvements",
        "template": "Review the following {language} code for bugs, style issues, and improvements:\n\n```{language}\n{code}\n```",
        "arguments": [
            {"name": "code", "description": "Source code to review", "required": True},
            {
                "name": "language",
                "description": "Programming language",
                "required": True,
            },
        ],
    },
    "explain": {
        "description": "Explain a concept in simple terms",
        "template": "Explain the following concept in simple terms:\n\n{concept}",
        "arguments": [
            {"name": "concept", "description": "Concept to explain", "required": True},
        ],
    },
}


async def _handle_prompts_get(params: dict | None, req_id: int | str | None) -> dict:
    """Get a specific prompt template with arguments filled in."""
    if params is None or "name" not in params:
        return _rpc_error(
            JSONRPCError.INVALID_PARAMS, "Missing 'name' parameter", req_id
        )

    name = params["name"]
    if name not in _PROMPTS:
        return _rpc_error(
            JSONRPCError.INVALID_PARAMS, f"Unknown prompt: {name}", req_id
        )

    prompt_def = _PROMPTS[name]
    arguments = params.get("arguments", {})

    # Enforce declared required arguments. The regex substitution below leaves the
    # literal placeholder ("{text}") in place for a missing key, so without this
    # check a caller that omits a required arg would get a malformed prompt with
    # unfilled placeholders instead of an INVALID_PARAMS error.
    missing = [
        a["name"]
        for a in prompt_def["arguments"]
        if a.get("required") and a["name"] not in arguments
    ]
    if missing:
        return _rpc_error(
            JSONRPCError.INVALID_PARAMS,
            f"Missing required argument(s): {', '.join(missing)}",
            req_id,
        )

    try:
        import re

        template = re.sub(
            r"\{(\w+)\}",
            lambda m: str(arguments.get(m.group(1), m.group(0))),
            prompt_def["template"],
        )
    except (KeyError, ValueError):
        return _rpc_error(
            JSONRPCError.INVALID_PARAMS, "Missing template argument", req_id
        )

    return _rpc_response(
        {
            "description": f"Prompt template: {name}",
            "messages": [
                {"role": "user", "content": {"type": "text", "text": template}},
            ],
        },
        req_id,
    )


_METHODS["prompts/get"] = _handle_prompts_get


# ── Endpoint ──


# The 2024-11-05 HTTP+SSE transport: a GET opens the stream and names the URL to post to,
# and every reply to a message posted there travels on that stream.
_SSE_SESSIONS: dict[str, tuple[str, asyncio.Queue]] = {}


def _headers(request: Request) -> Any:
    return getattr(request, "headers", None) or {}


def _foreign_origin(request: Request) -> str | None:
    """Why a browser page that is neither local nor listed is refused, or ``None`` when it may go
    through. MCP servers must check ``Origin`` on every request, with a credential or without (DNS
    rebinding). The reason is a sentence and not a body: the JSON-RPC routes answer it in their own
    error shape and the REST reads raise it, so no route has to return a response its own type
    annotation forbids."""
    headers = _headers(request)
    origin = headers.get("origin")
    if not origin or origin_ok(origin, headers.get("host")):
        return None
    return "Forbidden: Origin not allowed"


def _origin_refused(request: Request) -> Response | None:
    """The same refusal in the JSON-RPC error shape the ``/v1/mcp`` JSON-RPC routes answer with, or
    ``None`` when the request may go through."""
    reason = _foreign_origin(request)
    if reason is None:
        return None
    return JSONResponse(
        _rpc_error(JSONRPCError.INVALID_REQUEST, reason),
        status_code=403,
    )


@router.post("/mcp", response_model=None)
async def mcp_endpoint(request: Request):
    """MCP over one POST (the reply in its response), or a message of an SSE session."""
    if refused := _origin_refused(request):
        return refused
    session_id = getattr(request, "query_params", {}).get("session")
    if session_id is None:
        return await _mcp_message(request)
    from ..auth_guard import resolve_owner

    session = _SSE_SESSIONS.get(session_id)
    if session is None or session[0] != resolve_owner(request):
        return Response(status_code=404)
    reply = await _mcp_message(request, stream_to=(session_id, session[1]))
    if reply.status_code >= 400:
        return reply  # refused: the caller reads it here
    if reply.body:
        await session[1].put(bytes(reply.body).decode())
    return Response(status_code=202)


@router.delete("/mcp", response_model=None)
async def mcp_end_session(request: Request):
    """A client ends its session."""
    from ..auth_guard import check_permission as _check_permission
    from ..auth_guard import resolve_owner

    if refused := _origin_refused(request):
        return refused
    _check_permission(request, "can_infer")
    sid = _headers(request).get(protocol.Wire.SESSION_HEADER)
    if not sid:
        return Response(status_code=405, headers={"Allow": "POST"})
    owner = resolve_owner(request)
    if not _SESSIONS.holds(sid, owner):
        return Response(status_code=404)
    _IN_FLIGHT.cancel_session(owner, sid)
    _SESSIONS.close(sid)
    return Response(status_code=204)


def _stamped(message: dict, method: str) -> dict:
    """What 2026-07-28 asks of every result."""
    result = message.get("result")
    if isinstance(result, dict):
        result.setdefault("resultType", "complete")
        result.setdefault("_meta", {})[f"{protocol.Wire.META}serverInfo"] = (
            _server_info()
        )
        if method == "server/discover" or method.endswith("list"):
            static = not method.startswith("resources/")
            result.setdefault("ttlMs", 300_000 if static else 0)
            result.setdefault("cacheScope", "private")
        elif method == "resources/read":
            result.setdefault("ttlMs", 0)
            result.setdefault("cacheScope", "private")
    return message


def _reply(message: dict, stateless: bool, method: str) -> JSONResponse:
    if not stateless:
        return JSONResponse(message)
    error = message.get("error")
    status = protocol.STATELESS_STATUS.get(error["code"], 200) if error else 200
    return JSONResponse(_stamped(message, method), status_code=status)


def _unparsed_reply(request: Request, code: int, message: str) -> JSONResponse:
    """An error about a body that never became an object (invalid JSON, an array, a scalar).

    A 2026-07-28 caller is told by its HTTP status too, and the generation is known from the
    protocol-version header — the body is the thing that is broken, so it cannot say."""
    return _reply(
        _rpc_error(code, message, None),
        protocol.is_stateless({}, _headers(request).get("mcp-protocol-version")),
        "",
    )


async def _mcp_message(request: Request, stream_to: tuple | None = None):
    """MCP JSON-RPC endpoint.

    Per JSON-RPC 2.0 spec, notifications (requests without an 'id') MUST NOT
    receive a response. We acknowledge them silently.
    """
    registry = request.app.state.registry
    from pydantic import ValidationError

    from ..auth_guard import check_permission as _check_permission
    from .models import check_model_access

    # an MCP permission/auth denial must return a JSON-RPC error object (not the
    # OpenAI HTTP envelope a JSON-RPC client can't parse). _check_permission raises
    # HTTPException — convert it. id is unknown (body not parsed yet) → null per JSON-RPC.
    try:
        _check_permission(request, "can_infer")
    except HTTPException as _perm_err:
        return JSONResponse(
            _rpc_error(
                JSONRPCError.INVALID_REQUEST, f"Forbidden: {_perm_err.detail}", None
            ),
            status_code=_perm_err.status_code,
        )

    # (protocol conformance): parse + validate the JSON-RPC envelope
    # OURSELVES. The endpoint previously took `req: JSONRPCRequest`, so FastAPI's
    # pydantic validation rejected malformed bodies (missing method, wrong-typed
    # params, invalid JSON) with an OpenAI-style HTTP error envelope — which a
    # JSON-RPC/MCP client cannot parse and which drops the request id. Emit proper
    # JSON-RPC 2.0 error objects (PARSE_ERROR / INVALID_REQUEST) instead.
    try:
        body = await request.json()
    except Exception:
        return _unparsed_reply(
            request, JSONRPCError.PARSE_ERROR, "Parse error: invalid JSON"
        )
    if isinstance(body, dict) and "method" not in body:
        if "result" in body or "error" in body:
            return Response(status_code=202)  # an answer of the client: nothing waits
    if not isinstance(body, dict):
        # Batch arrays / scalars are not supported — respond with a single error.
        return _unparsed_reply(
            request,
            JSONRPCError.INVALID_REQUEST,
            "Invalid Request: expected a JSON-RPC object",
        )
    # Per JSON-RPC 2.0 an explicit `id: null` is a REQUEST; only an OMITTED id is a
    # notification. pydantic collapses both to None, so read the RAW body to tell
    # them apart (previously `req.id is None` treated id:null as a notification).
    _raw_id = body.get("id")
    is_notification = "id" not in body
    try:
        req = JSONRPCRequest(**body)
    except ValidationError as e:
        if is_notification:
            return Response(status_code=202)
        _msg = (
            e.errors()[0].get("msg", "validation error")
            if e.errors()
            else "validation error"
        )
        return JSONResponse(
            _rpc_error(
                JSONRPCError.INVALID_REQUEST, f"Invalid Request: {_msg}", _raw_id
            )
        )
    # Model access is a compatibility seam, currently a no-op: all authenticated keys share every model.
    # Keep resolved ids here for callers that replace the seam; permission checks remain route-level.
    try:
        if req.method == "tools/call" and isinstance(req.params, dict):
            _p = req.params
            if _p.get("name") == "generate":
                _args = _p.get("arguments")
                _gen_model = _args.get("model") if isinstance(_args, dict) else None
                if not _gen_model:
                    # Resolve the default for the same compatibility seam.
                    try:
                        _gen_model = getattr(registry.get_engine(), "model_name", None)
                    except Exception:
                        _gen_model = None
                check_model_access(request, _gen_model)
            elif _p.get("name") in ("synthesize_speech", "generate_image"):
                # Resolve the modality's model for the compatibility seam.
                try:
                    from yunshu_engine.model_manager import ModelType

                    _mgr = registry.model_manager
                    _want = (
                        ModelType.TTS
                        if _p["name"] == "synthesize_speech"
                        else ModelType.IMAGE_GEN
                    )
                    _mid = None
                    if _mgr is not None:
                        for _e in _mgr.list_entries():
                            if _e.is_loaded and _e.model_type == _want:
                                _mid = _e.model_id
                                break
                except Exception:
                    _mid = None
                check_model_access(request, _mid)
        elif req.method == "resources/read" and isinstance(req.params, dict):
            # The same no-op seam applies to model metadata.
            _uri = req.params.get("uri", "")
            if isinstance(_uri, str) and _uri.startswith("yunshu://models/"):
                check_model_access(request, _uri.replace("yunshu://models/", "", 1))
    except HTTPException as _acc_err:
        if is_notification:
            return Response(status_code=202)
        return JSONResponse(
            _rpc_error(
                JSONRPCError.INVALID_REQUEST, f"Forbidden: {_acc_err.detail}", _raw_id
            ),
            status_code=_acc_err.status_code,
        )
    # is_notification was determined from the RAW body above (an OMITTED id, not an
    # explicit id:null). The Server MUST NOT reply to a Notification.

    if req.jsonrpc != "2.0":
        if is_notification:
            return Response(status_code=202)
        return JSONResponse(
            _rpc_error(JSONRPCError.INVALID_REQUEST, "Invalid jsonrpc version", req.id)
        )

    from ..auth_guard import resolve_owner

    headers = _headers(request)
    owner = resolve_owner(request)
    stateless = protocol.is_stateless(body, headers.get("mcp-protocol-version"))
    session = None
    if stateless:
        # no client notification exists over this transport (closing the response cancels): take and drop
        if is_notification:
            return Response(status_code=202)
        if refusal := protocol.stateless_refusal(body, headers):
            code, reason, data = refusal
            error = _rpc_error(code, reason, req.id)
            if data is not None:
                error["error"]["data"] = data
            return _reply(error, True, req.method)
        session = (
            "stateless"  # so that no notification of a handshake client can name it
        )
    elif stream_to is not None:
        session = f"sse:{stream_to[0]}"
    elif req.method != "initialize":
        session = headers.get(protocol.Wire.SESSION_HEADER)
        if session and not _SESSIONS.holds(session, owner):
            return JSONResponse(
                _rpc_error(JSONRPCError.INVALID_REQUEST, "Session not found", _raw_id),
                status_code=404,
            )

    if req.method == "notifications/cancelled" and is_notification:
        _IN_FLIGHT.cancel(owner, session, (req.params or {}).get("requestId"))
        return Response(status_code=202)

    handler = _METHODS.get(req.method)
    # 2026-07-28 removed the handshake and ping, and added server/discover
    removed = (
        ("initialize", "ping", "notifications/initialized")
        if stateless
        else ("server/discover",)
    )
    if req.method in removed:
        handler = None
    if handler is None:
        if is_notification:
            return Response(status_code=202)
        return _reply(
            _rpc_error(
                JSONRPCError.METHOD_NOT_FOUND, f"Method not found: {req.method}", req.id
            ),
            stateless,
            req.method,
        )

    failed = _rpc_error(JSONRPCError.INTERNAL_ERROR, "Internal error", req.id)

    async def _outcome(task: asyncio.Task) -> dict:
        try:
            message = task.result()
        except Exception as e:
            logger.error(f"MCP handler error for {req.method}: {e}", exc_info=True)
            # not str(e): it can carry a file or model path (the log above has it)
            message = failed
        return _stamped(message, req.method) if stateless else message

    params = req.params if isinstance(req.params, dict) else None
    meta = params.get("_meta") if params else None
    token = meta.get("progressToken") if isinstance(meta, dict) else None
    # a tools/call generation stops when the client goes away: the engine's decode loop only polls its cancel event
    cancel = threading.Event()
    context = _cancel_event.set(cancel)
    # a media tool asks the server's own routes, as this caller
    caller = mcp_media.CALLER.set(
        (
            getattr(request, "scope", {}).get("app"),
            {
                k: v
                for k, v in headers.items()
                if k.lower() in ("authorization", "x-api-key")
            },
        )
    )
    try:
        call = (
            handler(registry, req.params, req.id)
            if handler in _REGISTRY_METHODS
            else handler(req.params, req.id)
        )
        task = asyncio.create_task(call)  # carries the cancel event with it
    finally:
        _cancel_event.reset(context)
        mcp_media.CALLER.reset(caller)
    if not is_notification:
        _IN_FLIGHT.add(owner, session, req.id, task, cancel)

    long_call = req.method == "tools/call" and not is_notification
    pusher = None
    if long_call and stream_to is not None and token is not None:
        pusher = asyncio.create_task(_push_progress(stream_to[1], token, task))
    elif (
        long_call
        and stream_to is None  # its reply goes to the session's own stream
        and "text/event-stream" in headers.get("accept", "")
    ):
        done, _ = await asyncio.wait({task}, timeout=_QUICK_S)
        if not done:
            return StreamingResponse(
                protocol.answer_stream(
                    task, cancel, token=token, every_s=_PROGRESS_S, result=_outcome
                ),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

    async def _finished() -> bool:
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError:
            task.cancel()
            raise
        return not task.cancelled()

    try:
        finished = await run_with_disconnect_guard(
            request, _finished(), cancel_event=cancel
        )
    finally:
        if pusher is not None:
            pusher.cancel()
    if not finished or is_notification:  # the client left or cancelled: no response
        return Response(status_code=202)
    message = await _outcome(task)
    response = _reply(message, stateless, req.method)
    if (
        req.method == "initialize"
        and not stateless
        and stream_to is None
        and "result" in message
        and message["result"]["protocolVersion"] != "2024-11-05"
    ):
        response.headers["Mcp-Session-Id"] = _SESSIONS.open(owner)
    return response


async def _push_progress(queue: asyncio.Queue, token: Any, task: asyncio.Task) -> None:
    """Progress of a call whose reply goes to an HTTP+SSE stream."""
    loop = asyncio.get_running_loop()
    start = loop.time()
    ticks = 0
    while not task.done():
        message = protocol.progress_message(token, ticks, loop.time() - start)
        await queue.put(json.dumps(message))
        ticks += 1
        await asyncio.wait({task}, timeout=_PROGRESS_S)


@router.get("/mcp/tools")
async def mcp_tools_discovery(request: Request):
    """REST endpoint for MCP tool discovery."""
    from ..auth_guard import check_permission as _check_permission

    if refused := _origin_refused(request):
        return refused
    _check_permission(request, "can_infer")
    result = await _handle_tools_list(None, None)
    return result.get("result", {})


@router.get("/mcp/sse")
async def mcp_sse_endpoint(request: Request):
    """MCP SSE endpoint for streaming connections."""
    from ..auth_guard import check_permission as _check_permission

    if refused := _origin_refused(request):
        return refused
    _check_permission(request, "can_infer")

    from ..auth_guard import resolve_owner

    owner = resolve_owner(request)

    async def _event_stream():
        session_id = uuid.uuid4().hex
        replies: asyncio.Queue = asyncio.Queue()
        _SSE_SESSIONS[session_id] = (owner, replies)
        try:
            yield f"event: endpoint\ndata: /v1/mcp?session={session_id}\n\n"
            loop = asyncio.get_running_loop()
            last_ping = loop.time()
            while True:
                try:
                    reply = await asyncio.wait_for(replies.get(), 5)
                    yield f"event: message\ndata: {reply}\n\n"
                    continue
                except TimeoutError:
                    pass
                # Poll for disconnect every 5s
                try:
                    if await request.is_disconnected():
                        break
                except Exception:
                    logger.debug("SSE disconnect check failed", exc_info=True)
                    break
                # Send keepalive ping every 15s
                now = loop.time()
                if now - last_ping >= 15:
                    last_ping = now
                    yield "event: ping\ndata: {}\n\n"
        finally:
            _SSE_SESSIONS.pop(session_id, None)
            _IN_FLIGHT.cancel_session(owner, f"sse:{session_id}")

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )


# ── MCP Client endpoints (LLM → external MCP tool servers) ──


@router.get("/mcp/client/status")
async def mcp_client_status(request: Request) -> dict:
    """Get MCP client connection status and discovered tools."""
    from ..auth_guard import check_permission as _check_permission

    if reason := _foreign_origin(request):
        raise HTTPException(status_code=403, detail=reason)
    _check_permission(request, "can_infer")
    from ..auth_guard import is_admin

    mcp_mgr = getattr(request.app.state, "mcp_client", None)
    if mcp_mgr is None:
        return {"enabled": False, "connected_servers": 0, "total_tools": 0}
    stats = mcp_mgr.get_stats()
    # server names, URLs and tool names are the operator's; counts stay readable
    if not is_admin(request):
        return {
            "enabled": True,
            "connected_servers": stats.get("connected_servers", 0),
            "total_tools": stats.get("total_tools", 0),
        }
    return {"enabled": True, **stats}


@router.get("/mcp/client/tools")
async def mcp_client_tools(request: Request) -> dict:
    """List tools discovered from connected MCP servers.

    Returns tools in both MCP format and OpenAI function format.
    """
    from ..auth_guard import check_permission as _check_permission

    if reason := _foreign_origin(request):
        raise HTTPException(status_code=403, detail=reason)
    _check_permission(request, "can_infer")
    from ..auth_guard import is_admin

    if not is_admin(request):
        raise HTTPException(
            status_code=403,
            detail="Listing the MCP client's tools needs an admin key (the status route shows the counts).",
        )
    mcp_mgr = getattr(request.app.state, "mcp_client", None)
    if mcp_mgr is None:
        return {"tools": [], "openai_format": []}
    return {
        "tools": mcp_mgr.list_tools(),
        "openai_format": mcp_mgr.get_tools_as_openai(),
    }
