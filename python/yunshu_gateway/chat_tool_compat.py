"""Chat's deprecated function dialect and freeform custom tools over function templates.

Custom JSON arguments are buffered until complete, then unescaped once. The client sees
only the raw input string, never the internal object used by a local chat template.
"""

from __future__ import annotations

import json

from fastapi.responses import JSONResponse, StreamingResponse

from yunshu_engine.sse_frames import SSEFramer


def fold_legacy(data):
    if not isinstance(data, dict):
        return data
    out = dict(data)
    if out.get("tools") is not None:
        out.pop("functions", None)
        out.pop("function_call", None)
    if out.get("function_call") == {}:
        out.pop("function_call", None)
    functions, call = out.get("functions"), out.get("function_call")
    if functions is not None or call is not None:
        if functions is not None:
            if not isinstance(functions, list):
                raise ValueError("functions must be a list")
            out["tools"] = [{"type": "function", "function": f} for f in functions]
        if isinstance(call, dict) and call:
            if not call.get("name"):
                raise ValueError("function_call.name is required")
            out["tool_choice"] = {
                "type": "function",
                "function": {"name": call["name"]},
            }
        elif call is not None and call != {}:
            if call not in ("auto", "none"):
                raise ValueError(
                    "function_call must be auto, none, or an object with name"
                )
            out["tool_choice"] = call
        out["parallel_tool_calls"] = False
    choice = out.get("tool_choice")
    if isinstance(choice, dict) and choice.get("type") == "custom":
        custom = choice.get("custom")
        name = custom.get("name") if isinstance(custom, dict) else None
        if not name:
            raise ValueError("tool_choice.custom.name is required")
        out["tool_choice"] = {"type": "function", "function": {"name": name}}
    # A legacy result without a name belongs to the preceding assistant call.
    messages = out.get("messages")
    if isinstance(messages, list):
        previous_name = previous_id = None
        normalized = []
        for msg in messages:
            if isinstance(msg, dict):
                if msg.get("role") == "function" and not msg.get("name"):
                    if not previous_name:
                        raise ValueError("messages.name is required for role function")
                    msg = {**msg, "name": previous_name, "tool_call_id": previous_id}
                if msg.get("role") == "assistant":
                    calls = msg.get("tool_calls")
                    fn = (
                        (calls[0].get("function") or {})
                        if isinstance(calls, list)
                        and calls
                        and isinstance(calls[0], dict)
                        else msg.get("function_call")
                    )
                    previous_name = fn.get("name") if isinstance(fn, dict) else None
                    previous_id = (
                        calls[0].get("id")
                        if isinstance(calls, list)
                        and calls
                        and isinstance(calls[0], dict)
                        else None
                    )
            normalized.append(msg)
        out["messages"] = normalized
    return out


def fold_message(data):
    if not isinstance(data, dict):
        return data
    out = dict(data)
    call = out.get("function_call")
    if call is not None and call != {} and not out.get("tool_calls"):
        if (
            not isinstance(call, dict)
            or not isinstance(call.get("name"), str)
            or not call["name"]
        ):
            raise ValueError("messages.function_call.name is required")
        out["tool_calls"] = [
            {"id": "call_" + call["name"], "type": "function", "function": call}
        ]
    if out.get("role") == "function":
        if not isinstance(out.get("name"), str) or not out["name"]:
            raise ValueError("messages.name is required for role function")
        # Preserve the actual preceding modern id when the request-level fold supplied it.
        out.update(
            role="tool", tool_call_id=out.get("tool_call_id") or "call_" + out["name"]
        )
    if not isinstance(out.get("tool_calls"), list):
        return out  # absent, null, or something the schema refuses by name
    calls = []
    for tc in out["tool_calls"]:
        if isinstance(tc, dict) and tc.get("type") == "custom":
            custom = tc.get("custom")
            if (
                not isinstance(custom, dict)
                or not isinstance(custom.get("input"), str)
                or not custom.get("name")
            ):
                raise ValueError(
                    "messages.tool_calls.custom requires name and string input"
                )
            tc = {
                "id": tc.get("id", ""),
                "type": "function",
                "function": {
                    "name": custom["name"],
                    "arguments": json.dumps(
                        {"input": custom["input"]}, ensure_ascii=False
                    ),
                },
            }
        calls.append(tc)
    out["tool_calls"] = calls
    return out


def fold_tool(data):
    if not isinstance(data, dict):
        return data
    kind = data.get("type", "function")
    if kind == "function":
        if data.get("custom") is not None:
            raise ValueError("tools.custom is only allowed with type custom")
        return data
    if kind != "custom":
        if isinstance(data.get("function"), dict):
            return {**data, "type": "function"}
        raise ValueError(f"tools.type {kind!r} is not supported")
    custom = data.get("custom")
    if not isinstance(custom, dict) or not custom.get("name"):
        raise ValueError("tools.custom.name is required")
    fmt = custom.get("format") or {"type": "text"}
    if fmt != {"type": "text"}:
        raise ValueError(
            "tools.custom.format: only text is supported in chat completions"
        )
    return {
        "type": "function",
        "custom": custom,
        "function": {
            "name": custom["name"],
            "description": (custom.get("description") or "")
            + " Pass the complete raw tool input in the input string.",
            "parameters": {
                "type": "object",
                "properties": {"input": {"type": "string"}},
                "required": ["input"],
                "additionalProperties": False,
            },
        },
    }


class ToolDialect:
    def __init__(self, req):
        self.legacy = req.functions is not None or bool(req.function_call)
        self.custom = {t.function.name for t in req.tools or [] if t.custom is not None}
        self.pending: dict[tuple[int, int], dict] = {}

    def _custom_call(self, tc):
        fn = tc["function"]
        args = json.loads(fn.get("arguments") or "{}")
        if not isinstance(args, dict) or not isinstance(args.get("input"), str):
            raise ValueError("custom tool input must be a string")
        return {k: v for k, v in tc.items() if k != "function"} | {
            "type": "custom",
            "custom": {"name": fn["name"], "input": args["input"]},
        }

    def convert(self, body):
        for choice in body.get("choices", []):
            stream = "delta" in choice
            msg = choice.get("delta" if stream else "message", {})
            calls = msg.get("tool_calls") or []
            if self.legacy:
                if calls:
                    msg.pop("tool_calls", None)
                    msg["function_call"] = calls[0].get("function", {})
                    if not stream:
                        msg["content"] = None
                if choice.get("finish_reason") == "tool_calls":
                    choice["finish_reason"] = "function_call"
                continue
            converted = []
            for tc in calls:
                fn = tc.get("function") or {}
                key = (choice["index"], tc.get("index", 0))
                if stream and (fn.get("name") in self.custom or key in self.pending):
                    buf = self.pending.setdefault(
                        key,
                        {
                            "index": key[1],
                            "id": tc.get("id", ""),
                            "type": "function",
                            "function": {"name": fn.get("name", ""), "arguments": ""},
                        },
                    )
                    buf["function"]["arguments"] += fn.get("arguments") or ""
                elif fn.get("name") in self.custom:
                    converted.append(self._custom_call(tc))
                else:
                    converted.append(tc)
            if stream and choice.get("finish_reason"):
                for key in list(self.pending):
                    if key[0] == choice["index"]:
                        converted.append(self._custom_call(self.pending.pop(key)))
            if calls or converted:
                if converted:
                    msg["tool_calls"] = converted
                else:
                    msg.pop("tool_calls", None)
        return body


def adapt_response(resp, req):
    dialect = ToolDialect(req)
    if not dialect.legacy and not dialect.custom:
        return resp
    from .wire.chat_dialect import invalid_output_sse, validation_extension

    def convert(body):
        try:
            return dialect.convert(body)
        except ValueError as exc:
            message = str(exc)
            return {
                "error": {"message": message, "type": "invalid_structured_output"},
                "x_yunshu": validation_extension(message),
            }

    if isinstance(resp, StreamingResponse):
        inner = resp.body_iterator

        async def generate():
            framer = SSEFramer()
            try:
                async for piece in inner:
                    for frame in framer.feed(piece):
                        if not frame.data or frame.data == "[DONE]":
                            yield frame.raw
                        else:
                            original = json.loads(frame.data)
                            if "error" in original:
                                yield frame.raw
                                continue
                            body = convert(original)
                            if "error" in body:
                                yield invalid_output_sse(body["error"]["message"])
                                yield "data: [DONE]\n\n"
                                return
                            yield f"data: {json.dumps(body, ensure_ascii=False)}\n\n"
            finally:
                close = getattr(inner, "aclose", None)
                if close is not None:
                    await close()

        resp.body_iterator = generate()
    elif isinstance(resp, JSONResponse) and resp.status_code == 200:
        body = convert(json.loads(bytes(resp.body)))
        resp = JSONResponse(
            body,
            status_code=422 if "error" in body else 200,
            headers={
                k: v
                for k, v in resp.headers.items()
                if k not in ("content-length", "content-type")
            },
        )
    elif isinstance(resp, dict):
        body = convert(resp)
        resp = JSONResponse(body, status_code=422) if "error" in body else body
    return resp
