"""Gemini ``generateContent`` body -> the chat-completions body the shared route runs.

A Gemini request is parsed once here into the OpenAI chat shape (messages, tools, sampling,
response format); everything after that (message extraction, tool prompts, the engine call) is
the chat route's, so Gemini gets the same engine features without a second copy of them.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import Any

from ..request import SAMPLER_EXTRA_FIELDS


class GeminiRequestError(ValueError):
    """The body is not a valid generateContent request (HTTP 400, INVALID_ARGUMENT)."""


@dataclass
class GeminiOptions:
    """What the encoder needs from the request besides the chat body."""

    include_thoughts: bool = False
    candidate_count: int = 1


# VALIDATED: "either function calls or natural language" (Gemini API), i.e. auto with the same
# allowed-name restriction; ANY forces a call.
_MODES = {"AUTO": "auto", "NONE": "none", "ANY": "required", "VALIDATED": "auto"}

# hosted tools of the Gemini API that this server does not run; ignoring them would answer
# without the capability the caller asked for
_HOSTED_TOOLS = (
    "googleSearch",
    "google_search",
    "googleSearchRetrieval",
    "google_search_retrieval",
    "codeExecution",
    "code_execution",
    "urlContext",
    "url_context",
    "retrieval",
    "computerUse",
    "computer_use",
    "googleMaps",
    "google_maps",
    "fileSearch",
    "file_search",
    "mcpServers",
    "mcp_servers",
)


def _data_url(mime: str, data: str) -> str:
    return f"data:{mime};base64,{data}"


def _media_part(blob: dict, kind: str) -> dict:
    mime = str(blob.get("mimeType") or blob.get("mime_type") or "")
    if "data" not in blob:
        raise GeminiRequestError(f"{kind}: inlineData needs data")
    data = blob["data"]
    if isinstance(data, (bytes, bytearray)):
        data = base64.b64encode(data).decode()
    if mime == "application/pdf" or mime.startswith("text/"):
        # a document: the chat route reads its text layer (and page images for a vision model)
        return {
            "type": "file",
            "file": {"filename": "document", "file_data": _data_url(mime, data)},
        }
    if mime.startswith("image/"):
        return {"type": "image_url", "image_url": {"url": _data_url(mime, data)}}
    if mime.startswith("audio/"):
        fmt = {"mpeg": "mp3", "x-wav": "wav", "wave": "wav"}.get(
            mime.split("/", 1)[1], mime.split("/", 1)[1]
        )
        return {"type": "input_audio", "input_audio": {"data": data, "format": fmt}}
    if mime.startswith("video/"):
        return {"type": "video_url", "video_url": {"url": _data_url(mime, data)}}
    raise GeminiRequestError(f"{kind}: unsupported mimeType {mime!r}")


def _file_part(f: dict) -> dict:
    uri = str(f.get("fileUri") or f.get("file_uri") or "")
    mime = str(f.get("mimeType") or f.get("mime_type") or "")
    if not uri.startswith(("http://", "https://", "data:")):
        raise GeminiRequestError(f"fileData: unsupported fileUri {uri[:60]!r}")
    if uri.startswith("data:") and (
        mime == "application/pdf" or mime.startswith("text/")
    ):
        return {"type": "file", "file": {"filename": "document", "file_data": uri}}
    if mime.startswith("image/") or not mime:
        return {"type": "image_url", "image_url": {"url": uri}}
    if mime.startswith("video/"):
        return {"type": "video_url", "video_url": {"url": uri}}
    raise GeminiRequestError(f"fileData: unsupported mimeType {mime!r}")


def _system_text(si: Any) -> str:
    if isinstance(si, str):
        return si
    parts = si.get("parts") if isinstance(si, dict) else None
    return "\n".join(p.get("text", "") for p in parts or [] if isinstance(p, dict))


def _turn(
    role: str, content: list[dict], calls: list[dict], reasoning: list[str]
) -> dict[str, Any] | None:
    """One chat message of the parts collected so far; None when there are none."""
    if not (content or calls or reasoning):
        return None
    msg: dict[str, Any] = {"role": role}
    texts = [c["text"] for c in content if c["type"] == "text"]
    if len(texts) == len(content):
        msg["content"] = "\n".join(texts) if texts else (None if calls else "")
    else:
        msg["content"] = content
    if calls:
        msg["tool_calls"] = calls
    if reasoning:
        msg["reasoning_content"] = "".join(reasoning)
    return msg


def _contents_to_messages(contents: Any) -> list[dict]:
    if not isinstance(contents, list) or not contents:
        raise GeminiRequestError("contents is required")
    messages: list[dict] = []
    call_no = 0
    pending_ids: dict[
        str, list[str]
    ] = {}  # function name -> unanswered call ids, in order
    for item in contents:
        if not isinstance(item, dict):
            raise GeminiRequestError("contents[]: must be an object")
        role = "assistant" if item.get("role") == "model" else "user"
        parts = item.get("parts")
        if isinstance(parts, str):
            parts = [{"text": parts}]
        if not isinstance(parts, list):
            raise GeminiRequestError("contents[].parts is required")
        content: list[dict] = []
        reasoning: list[str] = []
        calls: list[dict] = []
        results: list[dict] = []
        for p in parts:
            if not isinstance(p, dict):
                raise GeminiRequestError("parts[]: must be an object")
            if "text" in p:
                if p.get("thought"):
                    reasoning.append(p["text"])
                else:
                    content.append({"type": "text", "text": p["text"]})
            elif "inlineData" in p or "inline_data" in p:
                content.append(
                    _media_part(p.get("inlineData") or p["inline_data"], "inlineData")
                )
            elif "fileData" in p or "file_data" in p:
                content.append(_file_part(p.get("fileData") or p["file_data"]))
            elif "functionCall" in p or "function_call" in p:
                fc = p.get("functionCall") or p["function_call"]
                call_no += 1
                cid = fc.get("id") or f"call_{call_no}"
                pending_ids.setdefault(fc.get("name", ""), []).append(cid)
                calls.append(
                    {
                        "id": cid,
                        "type": "function",
                        "function": {
                            "name": fc.get("name", ""),
                            "arguments": json.dumps(
                                fc.get("args") or {}, ensure_ascii=False
                            ),
                        },
                    }
                )
            elif "executableCode" in p or "executable_code" in p:
                # our own codeExecution answer sent back: the call the model made
                code = p.get("executableCode") or p["executable_code"]
                call_no += 1
                cid = f"call_{call_no}"
                pending_ids.setdefault("code_interpreter", []).append(cid)
                calls.append(
                    {
                        "id": cid,
                        "type": "function",
                        "function": {
                            "name": "code_interpreter",
                            "arguments": json.dumps(
                                {"code": code.get("code", "")}, ensure_ascii=False
                            ),
                        },
                    }
                )
            elif "codeExecutionResult" in p or "code_execution_result" in p:
                ran = p.get("codeExecutionResult") or p["code_execution_result"]
                queue = pending_ids.get("code_interpreter") or []
                # the call's turn ends here; what follows is the model reading the result
                turn = _turn(role, content, calls, reasoning)
                messages.extend([turn] if turn else [])
                content, calls, reasoning = [], [], []
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": queue.pop(0) if queue else f"call_{call_no}",
                        "name": "code_interpreter",
                        "content": str(ran.get("output") or "(no output)"),
                    }
                )
            elif "functionResponse" in p or "function_response" in p:
                fr = p.get("functionResponse") or p["function_response"]
                name = fr.get("name", "")
                queue = pending_ids.get(name) or []
                cid = fr.get("id") or (queue.pop(0) if queue else f"call_{call_no + 1}")
                response = fr.get("response")
                results.append(
                    {
                        "role": "tool",
                        "tool_call_id": cid,
                        "name": name,
                        "content": response
                        if isinstance(response, str)
                        else json.dumps(
                            response if response is not None else {}, ensure_ascii=False
                        ),
                    }
                )
            else:
                raise GeminiRequestError(
                    "parts[]: expected text, inlineData, fileData, functionCall or functionResponse"
                )
        if results:
            messages.extend(results)
        if turn := _turn(role, content, calls, reasoning):
            messages.append(turn)
    return messages


def json_schema(schema: Any) -> Any:
    """A Gemini ``Schema`` (OpenAPI subset: upper-case type names, ``nullable``, string-encoded
    integer bounds, ``propertyOrdering``) as plain JSON Schema; real JSON Schema passes through."""
    if isinstance(schema, list):
        return [json_schema(x) for x in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for key, val in schema.items():
        if key in ("propertyOrdering", "property_ordering"):
            continue
        if key == "type" and isinstance(val, str):
            out[key] = val.lower()
        elif key in ("properties", "$defs", "definitions") and isinstance(val, dict):
            out[key] = {k: json_schema(v) for k, v in val.items()}
        elif key in _INT_BOUNDS and isinstance(val, str) and val.lstrip("-").isdigit():
            out[key] = int(val)
        elif key in ("minimum", "maximum") and isinstance(val, str):
            try:
                out[key] = float(val)
            except ValueError:
                out[key] = val
        else:
            out[key] = json_schema(val)
    if out.pop("nullable", False) and isinstance(out.get("type"), str):
        out["type"] = [out["type"], "null"]
    return out


_INT_BOUNDS = (
    "minItems",
    "maxItems",
    "minLength",
    "maxLength",
    "minProperties",
    "maxProperties",
)


def _tools(tools: Any) -> list[dict]:
    out: list[dict] = []
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        from ...gemini_tools import SUPPORTED

        for hosted in _HOSTED_TOOLS:
            if hosted in SUPPORTED:
                continue  # run by the server tools (gemini_tools.run)
            if t.get(hosted) is not None:
                raise GeminiRequestError(
                    f"tools: {hosted} is a hosted Gemini tool and is not supported; "
                    "declare it as a functionDeclaration instead."
                )
        for fd in t.get("functionDeclarations") or t.get("function_declarations") or []:
            if not isinstance(fd, dict) or not isinstance(fd.get("name"), str):
                raise GeminiRequestError(
                    "tools: every functionDeclaration needs a name."
                )
            fn: dict[str, Any] = {"name": fd["name"]}
            if fd.get("description"):
                fn["description"] = fd["description"]
            schema = fd.get("parametersJsonSchema") or fd.get("parameters")
            if schema:
                fn["parameters"] = json_schema(schema)
            out.append({"type": "function", "function": fn})
    return out


def _tool_choice(cfg: Any, tools: list[dict]) -> Any:
    fcc = (cfg or {}).get("functionCallingConfig") or (cfg or {}).get(
        "function_calling_config"
    )
    if not fcc:
        return None
    mode = _MODES.get(str(fcc.get("mode") or "AUTO").upper())
    if mode is None:
        raise GeminiRequestError(f"toolConfig: unknown mode {fcc.get('mode')!r}")
    allowed = allowed_names(cfg)
    if mode == "required" and len(allowed) == 1:
        return {"type": "function", "function": {"name": allowed[0]}}
    return mode


def allowed_names(cfg: Any) -> list[str]:
    fcc = (cfg or {}).get("functionCallingConfig") or (cfg or {}).get(
        "function_calling_config"
    )
    names = (fcc or {}).get("allowedFunctionNames") or (fcc or {}).get(
        "allowed_function_names"
    )
    return [str(n) for n in names or []]


def _response_format(gc: dict) -> dict | None:
    mime = gc.get("responseMimeType") or gc.get("response_mime_type")
    schema = (
        gc.get("responseJsonSchema")
        or gc.get("response_json_schema")
        or gc.get("responseSchema")
        or gc.get("response_schema")
    )
    if mime not in (None, "", "text/plain", "application/json", "text/x.enum"):
        raise GeminiRequestError(
            f"generationConfig.responseMimeType {mime!r} is not supported "
            "(text/plain, application/json, text/x.enum)"
        )
    if mime == "text/x.enum":
        choices = (schema or {}).get("enum") if isinstance(schema, dict) else None
        if not choices:
            raise GeminiRequestError(
                "responseMimeType text/x.enum needs a responseSchema with an enum"
            )
        return {"guided_choice": [str(c) for c in choices]}
    if mime == "application/json" or schema:
        if schema:
            return {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "response", "schema": json_schema(schema)},
                }
            }
        return {"response_format": {"type": "json_object"}}
    return None


def _check_generation_config(body: dict, gc: dict) -> None:
    """Fields that would change the answer and that this server cannot honour are an error."""
    if body.get("cachedContent") or body.get("cached_content"):
        raise GeminiRequestError(
            "cachedContent is not supported; the prefix cache is automatic."
        )
    mods = gc.get("responseModalities") or gc.get("response_modalities")
    if mods and any(str(m).upper() != "TEXT" for m in mods):
        raise GeminiRequestError(
            "generationConfig.responseModalities: only TEXT is supported "
            "(use /v1/audio/speech or /v1/images/generations for audio / image output)."
        )
    if gc.get("speechConfig") or gc.get("speech_config"):
        raise GeminiRequestError("generationConfig.speechConfig is not supported.")
    ss = body.get("safetySettings") or body.get("safety_settings")
    if ss is not None and not (
        isinstance(ss, list) and all(isinstance(x, dict) for x in ss)
    ):
        raise GeminiRequestError("safetySettings must be a list of objects")
    mtk = gc.get("topK", gc.get("top_k"))
    if mtk is not None and not isinstance(mtk, (int, float)):
        raise GeminiRequestError("generationConfig.topK must be a number")


def to_chat_body(
    body: dict, model: str, *, stream: bool
) -> tuple[dict[str, Any], GeminiOptions]:
    """The chat-completions body for a generateContent ``body``, plus encoder options."""
    if not isinstance(body, dict):
        raise GeminiRequestError("request body must be a JSON object")
    messages = _contents_to_messages(body.get("contents"))
    si = body.get("systemInstruction") or body.get("system_instruction")
    if si:
        text = _system_text(si)
        if text:
            messages.insert(0, {"role": "system", "content": text})
    gc = body.get("generationConfig") or body.get("generation_config") or {}
    if not isinstance(gc, dict):
        raise GeminiRequestError("generationConfig must be an object")
    out: dict[str, Any] = {"model": model, "messages": messages, "stream": stream}
    if stream:
        out["stream_options"] = {"include_usage": True}
    for src, dst in (
        ("temperature", "temperature"),
        ("topP", "top_p"),
        ("topK", "top_k"),
        ("seed", "seed"),
        ("presencePenalty", "presence_penalty"),
        ("frequencyPenalty", "frequency_penalty"),
        ("maxOutputTokens", "max_tokens"),
    ):
        val = gc.get(src, gc.get(_snake(src)))
        if val is not None:
            out[dst] = val
    # extension: llama.cpp-named extra samplers (Gemini has none), snake or camel case
    for name in SAMPLER_EXTRA_FIELDS:
        val = gc.get(name, gc.get(_camel(name)))
        if val is not None:
            out[name] = val
    stops = gc.get("stopSequences") or gc.get("stop_sequences")
    if stops:
        out["stop"] = list(stops)
    n = gc.get("candidateCount") or gc.get("candidate_count") or 1
    if n != 1:
        out["n"] = int(n)
    if gc.get("responseLogprobs") or gc.get("response_logprobs"):
        out["logprobs"] = True
        top = gc.get("logprobs")
        if isinstance(top, int):
            out["top_logprobs"] = top
    _check_generation_config(body, gc)
    rf = _response_format(gc)
    if rf:
        out.update(rf)
    tools = _tools(body.get("tools"))
    if tools:
        cfg = body.get("toolConfig") or body.get("tool_config")
        allowed = allowed_names(cfg)
        if allowed:  # only these functions may be called, whatever the mode
            known = {t["function"]["name"] for t in tools}
            missing = [n for n in allowed if n not in known]
            if missing:
                raise GeminiRequestError(
                    f"toolConfig: allowedFunctionNames {missing} are not declared in tools"
                )
            tools = [t for t in tools if t["function"]["name"] in allowed]
        out["tools"] = tools
        choice = _tool_choice(cfg, tools)
        if choice is not None:
            out["tool_choice"] = choice
    tc = gc.get("thinkingConfig") or gc.get("thinking_config") or {}
    opts = GeminiOptions(
        include_thoughts=bool(tc.get("includeThoughts") or tc.get("include_thoughts")),
        candidate_count=int(n),
    )
    budget = tc.get("thinkingBudget", tc.get("thinking_budget"))
    level = tc.get("thinkingLevel") or tc.get("thinking_level")
    if budget is not None:
        if budget == 0:
            out["enable_thinking"] = False
        else:
            out["enable_thinking"] = True
            if isinstance(budget, int) and budget > 0:
                out["thinking_budget"] = budget
    elif level:
        out["reasoning_effort"] = str(level).lower()
    return out, opts


def _camel(name: str) -> str:
    head, *rest = name.split("_")
    return head + "".join(w.capitalize() for w in rest)


def _snake(name: str) -> str:
    return "".join("_" + c.lower() if c.isupper() else c for c in name)
