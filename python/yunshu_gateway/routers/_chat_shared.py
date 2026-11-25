"""Request helpers shared by the chat, completions, responses and anthropic routers: LoRA
acquire / release, constraint and logit_bias parsing (HTTP 400), sampling bounds, per-choice
seeds, message media probes and the generic tool system prompt. Moved verbatim out of
``routers/chat.py`` so no router imports another router's private names."""

from __future__ import annotations

import logging
import math

from fastapi import HTTPException

from ..wire.image_url import is_safe_image_url
from ..wire.parsers.openai_messages import ToolChoiceFunction, ToolDefinition
from ..wire.request import RequestError, normalize_logit_bias, parse_response_format

logger = logging.getLogger(__name__)


def validate_sampling_params(temperature: float, max_tokens: int, top_p: float) -> None:
    """Validate sampling parameters that the Pydantic Field constraints may not fully catch.

    Returns normally if valid, raises HTTPException(422) if invalid.

    Note: max_tokens=0 passes here because /v1/completions takes it (echo-only scoring); the
    chat request model rejects it with a 400 before this runs.
    """
    if temperature < 0 or temperature > 2:
        raise HTTPException(
            status_code=422,
            detail=f"temperature must be in [0, 2], got {temperature}",
        )
    if max_tokens < 0 or max_tokens > 1048576:
        raise HTTPException(
            status_code=422,
            detail=f"max_tokens must be in [0, 1048576], got {max_tokens}",
        )
    # Pydantic Field declares `ge=0.0, le=1.0` (both inclusive)
    # — was inconsistent with this check which rejected 0.0. Accept the full
    # [0, 1] range to match Pydantic and OpenAI behavior. Filter NaN/Inf.

    if math.isnan(top_p) or math.isinf(top_p) or top_p < 0 or top_p > 1:
        raise HTTPException(
            status_code=422,
            detail=f"top_p must be in [0, 1], got {top_p}",
        )


def apply_lora_adapter(engine, adapter_id: str | None) -> str | None:
    """Apply a LoRA adapter to the engine for this request.

    Returns the adapter_id if loaded, None if not applicable.
    The caller must call release_lora_adapter() after generation.

    Uses acquire_adapter/release_adapter (ref-counted) instead of
    load_adapter/unload_adapter to prevent concurrent-request eviction.
    """
    if not adapter_id:
        return None
    # A requested adapter that doesn't exist must be a hard error — NEVER silently
    # fall through to base-model output as a 200 OK (the caller asked for a fine-tuned
    # model and would have no way to know they got the wrong weights). Both paths below
    # raise HTTPException(404) when the adapter isn't registered/acquirable.
    lora_mgr = getattr(engine, "get_lora_manager", lambda: None)()
    # LoRA concurrency keystone: for engines that self-manage LoRA (Engine),
    # do NOT acquire/apply here on the event loop — the engine acquires+applies inside its
    # executor closure, serialized with generation, so the model is never mutated off-thread
    # while another request generates. Just validate existence and pass the id through.
    # VLM/legacy engines (no flag) acquire here.
    if getattr(engine, "_self_manages_lora", False):
        # Validate the adapter is registered up-front so a typo/unknown id 404s instead of
        # silently generating on the base model inside the executor closure.
        if lora_mgr is not None and not lora_mgr.is_registered(adapter_id):
            raise HTTPException(
                status_code=404,
                detail=f"LoRA adapter '{adapter_id}' is not registered",
            )
        return adapter_id
    if lora_mgr is None:
        raise HTTPException(
            status_code=400,
            detail=f"LoRA adapter '{adapter_id}' requested but this engine has no LoRA manager",
        )
    if lora_mgr.acquire_adapter(adapter_id):
        return adapter_id
    raise HTTPException(
        status_code=404,
        detail=f"LoRA adapter '{adapter_id}' could not be acquired (not registered?)",
    )


def release_lora_adapter(engine, adapter_id: str | None) -> None:
    """Release a LoRA adapter after generation completes.

    Uses release_adapter (decrements ref count) instead of unload_adapter.
    The adapter stays loaded for reuse until LRU eviction or explicit unload.
    """
    if not adapter_id:
        return
    # Self-managing engines release inside their executor closure (keystone).
    if getattr(engine, "_self_manages_lora", False):
        return
    # Runs in the `finally` of every response path, after or instead of the terminal event: a
    # raise here turned a finished completion into a 500 / a stream cut after [DONE] (mlx2
    # 3dc6f0f). A release that fails is logged; the response still reaches the client.
    try:
        lora_mgr = getattr(engine, "get_lora_manager", lambda: None)()
        if lora_mgr is not None:
            lora_mgr.release_adapter(adapter_id)
    except Exception:
        logger.warning("LoRA adapter release failed for %s", adapter_id, exc_info=True)


def parse_response_format_or_400(
    response_format: dict | None, grammar: dict | None = None
) -> dict | str | None:
    """The request's constraint spec; an unsupported construct is a 400."""
    try:
        return parse_response_format(response_format, grammar)
    except RequestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def normalized_logit_bias_or_400(req) -> dict[int, float] | None:
    """Validated int-keyed logit_bias for handlers that do not run a pydantic validator (400)."""
    try:
        return normalize_logit_bias(req.logit_bias)
    except RequestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def messages_have_images(messages: list[dict]) -> bool:
    """Check if any message contains image content.

    Handles all OpenAI image content types:
    - image_url (with url field — http/https/data URLs)
    - image (with image_url or data field — some models)
    - image_data (base64 inline)
    """
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    ptype = part.get("type", "")
                    if ptype in ("image_url", "image", "image_data"):
                        # Validate URL scheme + host for image_url to prevent SSRF.
                        # Some SDKs send the bare-string form
                        # {"image_url": "https://…"} (not the {"url": …} object). The old
                        # `.get("image_url", {}).get("url")` then called .get on a str →
                        # AttributeError → opaque 500. Coerce the string form first.
                        _iu = part.get("image_url", {})
                        if isinstance(_iu, str):
                            _iu = {"url": _iu}
                        url = part.get("url", "") or (
                            _iu.get("url", "") if isinstance(_iu, dict) else ""
                        )
                        if url and not is_safe_image_url(url):
                            url_low = url.lower()
                            _safe = ("http://", "https://", "data:")
                            if not any(url_low.startswith(s) for s in _safe):
                                _msg = f"Image URL must use http, https, or data scheme, got '{url[:80]}'"
                            else:
                                _msg = f"Image URL blocked by SSRF protection (private/internal host): '{url[:80]}'"
                            raise HTTPException(status_code=400, detail=_msg)
                        return True
    return False


def messages_have_audio(messages: list[dict]) -> bool:
    """Check if any message contains audio content."""
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in (
                    "input_audio",
                    "audio_url",
                ):
                    return True
    return False


def messages_have_video(messages: list[dict]) -> bool:
    """Check if any message contains video content."""
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in (
                    "video_url",
                    "video_file",
                ):
                    return True
    return False


def inject_tool_system_prompt(
    messages: list[dict],
    tools: list[ToolDefinition],
    tool_choice: str | ToolChoiceFunction | None = None,
    parallel_tool_calls: bool = True,
    engine=None,
) -> list[dict]:
    """Inject tool definitions into the system prompt.

    For models without native tool calling, we inject tool descriptions
    into the system message so the model can generate tool calls.

    Supports tool_choice:
    - "auto" (default): model decides whether to call tools
    - "none": tools provided but model must NOT call them
    - {"type": "function", "function": {"name": "..."}}: force specific tool
    """
    if not tools:
        return messages

    # tool_choice="none": inject minimal info so model knows tools exist
    # but is instructed NOT to call them
    if tool_choice == "none":
        tool_prompt = (
            "You have access to tools, but you must NOT call any tools in this response. "
            "Respond to the user directly using your own knowledge.\n"
        )
        messages = list(messages)
        system_idx = None
        for i, msg in enumerate(messages):
            if msg.get("role") == "system":
                system_idx = i
                break
        if system_idx is not None:
            existing = messages[system_idx].get("content", "")
            messages[system_idx]["content"] = f"{existing}\n\n{tool_prompt}"
        else:
            messages.insert(0, {"role": "system", "content": tool_prompt})
        return messages

    tool_descriptions = []
    for tool in tools:
        func = tool.function
        desc = {
            "name": func.name,
            "description": func.description or "",
        }
        if func.parameters:
            desc["parameters"] = func.parameters
        tool_descriptions.append(desc)

    tool_prompt = (
        "You have access to the following tools. When you need to call a tool, "
        "output a tool call in the following format:\n"
        '<tool_call>{"name": "function_name", "arguments": {...}}</tool_call>\n\n'
    )
    if not parallel_tool_calls:
        tool_prompt += "You MUST make only ONE tool call per response.\n\n"
    tool_prompt += "Available tools:\n"
    for td in tool_descriptions:
        tool_prompt += f"- {td['name']}: {td['description']}\n"
        if "parameters" in td:
            tool_prompt += f"  Parameters: {td['parameters']}\n"

    # tool_choice = specific function: instruct model to call that tool
    # The explicit `<tool_call>{...}</tool_call>` shape is the ``yunshu_json``
    # tool format (yunshu_engine.tool_format), which every model's parse tries.
    _tool_format_example = '\nFormat: <tool_call>{"name": "<tool_name>", "arguments": {<args_json>}}</tool_call>'
    if isinstance(tool_choice, ToolChoiceFunction):
        forced_name = tool_choice.function.name
        tool_prompt += (
            f"\nYou MUST call the tool '{forced_name}'. "
            f"Do not respond with text — only output a tool call."
            f"{_tool_format_example}\n"
        )
    elif tool_choice == "auto" or tool_choice is None:
        tool_prompt += (
            "\nDecide whether to call a tool based on the user's request. "
            "If you can answer directly, do so. If you need a tool, use it."
            f"{_tool_format_example}\n"
        )
    elif tool_choice == "required":
        tool_prompt += (
            "\nYou MUST call at least one of the provided tools. "
            "Do NOT respond with only text — use a tool."
            f"{_tool_format_example}\n"
        )

    messages = list(messages)  # copy

    # Find existing system message and append
    system_idx = None
    for i, msg in enumerate(messages):
        if msg.get("role") == "system":
            system_idx = i
            break

    if system_idx is not None:
        existing = messages[system_idx].get("content", "")
        messages[system_idx]["content"] = f"{existing}\n\n{tool_prompt}"
    else:
        messages.insert(0, {"role": "system", "content": tool_prompt})

    return messages


def vlm_renders_tools(engine) -> bool:
    """True when ``engine`` accepts ``tools=`` and its chat template renders
    them natively (Engine.supports_native_tools)."""
    check = getattr(engine, "supports_native_tools", None)
    if not callable(check):
        return False
    try:
        return bool(check())
    except Exception:
        logger.debug("native tool support check failed", exc_info=True)
        return False


def per_choice_seed(user_seed: int | None, idx: int) -> int:
    """Per-choice seed for n>1 sampling.

    When the caller provides a seed, derive a stable per-choice seed (`seed + idx`)
    so n>1 with the same seed is reproducible across runs. When the caller
    does NOT provide a seed, manufacture a fresh time-based seed for each
    choice — otherwise all n iterations would share `seed=None`, and the
    mlx-lm `categorical_sampling` `@mx.compile` cache traps the first call's
    PRNG state, producing identical token streams for choices 2..n. This is
    the same family of bug seen for VLM determinism.
    """
    if user_seed is not None:
        # Choice 0 keeps the caller's seed (so n=1 and choice 0 of n>1 are the same stream);
        # the others add the index and wrap in the signed 64-bit range the API accepts.
        v = (int(user_seed) + int(idx)) & ((1 << 64) - 1)
        return v - (1 << 64) if v >= 1 << 63 else v
    import time as _t

    from yunshu_engine.orphan_adoption import AutoSeed

    return AutoSeed((_t.time_ns() + int(idx) * 1_000_003) & ((1 << 63) - 1))
