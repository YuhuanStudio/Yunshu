"""Chat web_search_options and mcp_servers use the existing Responses tool loop.

Requests opt into web search, named configured MCP servers or URL MCP servers, alongside
client function tools. The Responses JSON or SSE is translated to chat shape, with original
MCP result items in x_yunshu.mcp and URL citations in message.annotations.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, cast

from fastapi.responses import JSONResponse, StreamingResponse

from yunshu_engine.sse_frames import SSEFramer

_SEP = "\n\n"


def wants_web_search(req) -> bool:
    return getattr(req, "web_search_options", None) is not None


def _part(role: str, p: dict) -> dict | None:
    t = p.get("type")
    if t == "text":
        return {
            "type": "output_text" if role == "assistant" else "input_text",
            "text": p.get("text", ""),
        }
    if t == "image_url":
        url = (p.get("image_url") or {}).get("url", "")
        return {"type": "input_image", "image_url": url}
    if t == "input_audio":
        return {"type": "input_audio", "input_audio": p.get("input_audio") or {}}
    if t in ("audio_url", "video_url", "video_file"):
        return p
    if t == "file":
        return {"type": "input_file", **(p.get("file") or {})}
    from fastapi import HTTPException

    raise HTTPException(400, f"web_search_options does not support {t!r} content parts")


def messages_to_input(messages: list[dict]) -> list[dict]:
    """Chat message dicts (``extract_messages`` form) -> Responses input items."""
    items: list[dict] = []
    for m in messages:
        role = m.get("role")
        content = m.get("content")
        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": m.get("tool_call_id", ""),
                    "output": content
                    if isinstance(content, str)
                    else json.dumps(content),
                }
            )
            continue
        if role == "function":
            role = "tool"
        parts: list[dict] | str
        if isinstance(content, list):
            parts = [
                x
                for x in (
                    _part(cast(str, role), p) for p in content if isinstance(p, dict)
                )
                if x
            ]
        else:
            parts = content or ""
        if parts or not m.get("tool_calls"):
            item: dict = {"type": "message", "role": role, "content": parts}
            if role == "assistant" and m.get("reasoning_content"):
                items.append(
                    {
                        "type": "reasoning",
                        "summary": [],
                        "content": [
                            {"type": "reasoning_text", "text": m["reasoning_content"]}
                        ],
                    }
                )
            items.append(item)
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            items.append(
                {
                    "type": "function_call",
                    "call_id": tc.get("id", ""),
                    "name": fn.get("name", ""),
                    "arguments": fn.get("arguments", "{}"),
                }
            )
    return items


def _tool_choice(tc) -> Any:
    if tc is None or isinstance(tc, str):
        return tc
    d = tc.model_dump() if hasattr(tc, "model_dump") else dict(tc)
    name = (d.get("function") or {}).get("name")
    return {"type": "function", "name": name} if name else "auto"


def _text_format(rf: dict | None) -> dict | None:
    if not rf:
        return None
    if rf.get("type") == "json_schema":
        js = rf.get("json_schema") or {}
        return {
            "format": {
                "type": "json_schema",
                "name": js.get("name", "response"),
                "schema": js.get("schema") or {},
                "strict": bool(js.get("strict", False)),
            }
        }
    return {"format": {"type": rf.get("type", "text")}}


def to_responses_request(req, messages: list[dict], *, web_search: bool = True):
    """The Responses equivalent of a Chat request with hosted search or MCP tools."""
    from ..wire.parsers.responses import ResponsesRequest

    opts = dict(req.web_search_options or {})
    web: dict = {"type": "web_search"}
    for k in ("user_location", "search_context_size", "filters"):
        if opts.get(k) is not None:
            web[k] = opts[k]
    tools: list[dict] = [web] if web_search else []
    for t in req.tools or []:
        fn = t.function
        tools.append(
            {
                "type": "function",
                "name": fn.name,
                "description": fn.description,
                "parameters": fn.parameters,
            }
        )
    for server in req.mcp_servers or []:
        spec = {"server_label": server} if isinstance(server, str) else dict(server)
        tools.append({**spec, "type": "mcp", "require_approval": "never"})
    body: dict[str, Any] = {
        "model": req.model,
        "input": messages_to_input(messages),
        "tools": tools,
        "stream": bool(req.stream),
        "store": False,
        "max_output_tokens": req.effective_max_tokens(),
        "parallel_tool_calls": req.parallel_tool_calls,
    }
    for k in (
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "seed",
        "stop",
        "enable_thinking",
        "thinking_budget",
        "reasoning_effort",
        "repetition_penalty",
        "presence_penalty",
        "frequency_penalty",
        "user",
        "metadata",
        "logprobs",
        "top_logprobs",
        "stop_token_ids",
        "min_tokens",
        "ignore_eos",
        "suppress_tokens",
        "grammar",
        "lora_adapter",
        "xtc_probability",
        "xtc_threshold",
        "top_n_sigma",
        "prompt_cache_key",
        "cache_salt",
    ):
        v = getattr(req, k, None)
        if v is not None:
            body[k] = v
    if req.logit_bias:
        body["logit_bias"] = {str(k): v for k, v in req.logit_bias.items()}
    tc = _tool_choice(req.tool_choice)
    # web_search_options leaves the choice to the model (12-17: forcing round one made every message search, and the
    # console turns web search on by default). SPEC-63 (lead 12-19): every server-invented steer
    # is gone — the keyword steer (SPEC-51), the fetch steer and the announce-retry guard — the
    # client's tool_choice is the only forcing (rsi/STUDY-63.md §7); the bridge carries
    # enable_thinking through for the generation side (the wire parser folds chat_template_kwargs
    # into it).
    if tc is not None:
        body["tool_choice"] = tc
    tf = _text_format(req.response_format)
    if tf is not None:
        body["text"] = tf
    if req.stream and req.stream_options is not None:
        body["stream_options"] = {"include_usage": req.stream_options.include_usage}
    return ResponsesRequest(**body)


def _usage(u: dict | None) -> dict:
    u = u or {}
    out = {
        "prompt_tokens": u.get("input_tokens", 0),
        "completion_tokens": u.get("output_tokens", 0),
        "total_tokens": u.get("total_tokens", 0),
    }
    cached = (u.get("input_tokens_details") or {}).get("cached_tokens")
    if cached:
        out["prompt_tokens_details"] = {"cached_tokens": cached}
    reasoning = (u.get("output_tokens_details") or {}).get("reasoning_tokens")
    if reasoning:
        out["completion_tokens_details"] = {"reasoning_tokens": reasoning}
    return out


def _cite(a: dict, shift: int) -> dict:
    return {
        "type": "url_citation",
        "url_citation": {
            "start_index": a.get("start_index", 0) + shift,
            "end_index": a.get("end_index", 0) + shift,
            "url": a.get("url", ""),
            "title": a.get("title") or "",
        },
    }


def _reasoning_text(item: dict) -> str:
    parts = [c.get("text", "") for c in item.get("content") or []]
    if not any(parts):
        parts = [s.get("text", "") for s in item.get("summary") or []]
    return "".join(parts)


def completion_from_response(resp: dict, model: str) -> dict:
    """A finished Responses object -> a ``chat.completion``."""
    text = ""
    annotations: list[dict] = []
    reasoning: list[str] = []
    tool_calls: list[dict] = []
    searches: list[dict] = []
    mcp: list[dict] = []
    logprobs: list[dict] = []
    for it in resp.get("output") or []:
        ty = it.get("type")
        if ty == "message":
            for p in it.get("content") or []:
                if p.get("type") != "output_text":
                    continue
                if text and p.get("text"):
                    text += _SEP
                shift = len(text)
                text += p.get("text", "")
                logprobs += p.get("logprobs") or []
                annotations += [_cite(a, shift) for a in p.get("annotations") or []]
        elif ty == "reasoning":
            r = _reasoning_text(it)
            if r:
                reasoning.append(r)
        elif ty == "function_call":
            tool_calls.append(
                {
                    "id": it.get("call_id") or it.get("id", ""),
                    "type": "function",
                    "function": {
                        "name": it.get("name", ""),
                        "arguments": it.get("arguments", "{}"),
                    },
                }
            )
        elif ty in ("mcp_call", "mcp_list_tools"):
            mcp.append(it)
        elif ty == "web_search_call":
            searches.append(
                {
                    "query": (it.get("action") or {}).get("query"),
                    "status": it.get("status"),
                }
            )
    message: dict[str, Any] = {
        "role": "assistant",
        "content": text if text or not tool_calls else None,
        "annotations": annotations,
        "refusal": None,
    }
    if reasoning:
        message["reasoning_content"] = "\n".join(reasoning)
    if tool_calls:
        message["tool_calls"] = tool_calls
    if resp.get("status") == "incomplete":
        finish = "length"
    elif tool_calls:
        finish = "tool_calls"
    else:
        finish = "stop"
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex[:24],
        "object": "chat.completion",
        "created": int(resp.get("created_at") or time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish,
                "logprobs": {"content": logprobs, "refusal": None}
                if logprobs
                else None,
            }
        ],
        "usage": _usage(resp.get("usage")),
        # the usage is the context held; the sums over the search rounds are under server_tools
        "x_yunshu": {
            **(resp.get("x_yunshu") or {}),
            "web_search": searches,
            **({"mcp": mcp} if mcp else {}),
        },
    }


class _ChunkWriter:
    """Responses SSE events -> chat chunks."""

    def __init__(self, model: str, include_usage: bool):
        self.id = "chatcmpl-" + uuid.uuid4().hex[:24]
        self.created = int(time.time())
        self.model = model
        self.include_usage = include_usage
        self.items: dict[int, dict] = {}
        self.tool_idx: dict[int, int] = {}
        self.text_len = 0
        self.part_shift: dict[tuple[int, int], int] = {}
        self.annotations: list[dict] = []
        self.has_text = False
        self.role_sent = False
        self.finished = False

    def _frame(
        self, delta: dict, finish=None, usage=None, extra=None, logprobs=None
    ) -> bytes:
        obj: dict[str, Any] = {
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        if logprobs:
            obj["choices"][0]["logprobs"] = {"content": logprobs, "refusal": None}
        if usage is not None:
            obj["usage"] = usage
        elif self.include_usage:
            obj["usage"] = None
        if extra:
            obj["x_yunshu"] = extra
        return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode()

    def _search(self, item: dict | None, status: str) -> Any:
        """The state of one web search, by its call: a model may run several at once."""
        item = item or {}
        action = item.get("action") or {}
        progress = {
            "id": item.get("id"),
            "status": status,
            "query": action.get("query"),
        }
        # the search tool also opens a page it found: then there is an address and no words
        if action.get("url"):
            progress["url"] = action["url"]
        return self._delta({}, extra={"web_search": progress})

    def _delta(self, delta: dict, **kw) -> bytes:
        if not self.role_sent:
            delta = {"role": "assistant", **delta}
            self.role_sent = True
        return self._frame(delta, **kw)

    def feed(self, ev: dict) -> list[bytes]:
        t = ev.get("type", "")
        oi = ev.get("output_index", 0)
        out: list[bytes] = []
        if t == "response.output_item.added":
            it = ev.get("item") or {}
            self.items[oi] = it
            if it.get("type") == "function_call":
                k = len(self.tool_idx)
                self.tool_idx[oi] = k
                out.append(
                    self._delta(
                        {
                            "tool_calls": [
                                {
                                    "index": k,
                                    "id": it.get("call_id") or it.get("id", ""),
                                    "type": "function",
                                    "function": {
                                        "name": it.get("name", ""),
                                        "arguments": "",
                                    },
                                }
                            ]
                        }
                    )
                )
        elif t == "response.content_part.added":
            if (ev.get("part") or {}).get("type") == "output_text":
                if self.has_text:
                    out.append(self._delta({"content": _SEP}))
                    self.text_len += len(_SEP)
                self.part_shift[(oi, ev.get("content_index", 0))] = self.text_len
        elif t == "response.output_text.delta":
            d = ev.get("delta", "")
            if d or ev.get("logprobs"):
                self.has_text = self.has_text or bool(d)
                self.text_len += len(d)
                out.append(self._delta({"content": d}, logprobs=ev.get("logprobs")))
        elif t in (
            "response.reasoning_text.delta",
            "response.reasoning_summary_text.delta",
        ):
            d = ev.get("delta", "")
            if d:
                out.append(self._delta({"reasoning_content": d}))
        elif t == "response.function_call_arguments.delta":
            ki = self.tool_idx.get(oi)
            if ki is not None and ev.get("delta"):
                out.append(
                    self._delta(
                        {
                            "tool_calls": [
                                {"index": ki, "function": {"arguments": ev["delta"]}}
                            ]
                        }
                    )
                )
        elif t == "response.output_text.annotation.added":
            shift = self.part_shift.get((oi, ev.get("content_index", 0)), 0)
            self.annotations.append(_cite(ev.get("annotation") or {}, shift))
        elif t in (
            "response.web_search_call.in_progress",
            "response.web_search_call.searching",
        ):
            out.append(self._search(self.items.get(oi), "searching"))
        elif t == "response.web_search_call.completed":
            out.append(self._search(self.items.get(oi), "completed"))
        elif t == "response.output_item.done":
            it = ev.get("item") or {}
            if it.get("type") == "web_search_call":
                self.items[oi] = it
                if it.get("status") == "failed":
                    out.append(self._search(it, "failed"))
            elif it.get("type") in ("mcp_call", "mcp_list_tools"):
                out.append(self._delta({}, extra={"mcp": [it]}))
        elif t == "response.in_progress":
            out.append(
                self._delta({})
            )  # parsed chat traffic also keeps idle timers alive
        elif t in ("response.completed", "response.incomplete"):
            r = ev.get("response") or {}
            if self.annotations:
                out.append(self._delta({"annotations": self.annotations}))
            calls = any(
                i.get("type") == "function_call" for i in (r.get("output") or [])
            )
            finish = (
                "length"
                if t == "response.incomplete"
                else "tool_calls"
                if calls
                else "stop"
            )
            out.append(self._delta({}, finish=finish))
            if self.include_usage:
                u = _usage(r.get("usage"))
                obj = {
                    "id": self.id,
                    "object": "chat.completion.chunk",
                    "created": self.created,
                    "model": self.model,
                    "choices": [],
                    "usage": u,
                }
                out.append(f"data: {json.dumps(obj)}\n\n".encode())
            out.append(b"data: [DONE]\n\n")
            self.finished = True
        elif t in ("response.failed", "error"):
            r = ev.get("response") or {}
            err = r.get("error") or ev.get("error") or {}
            body = {
                "error": {
                    "message": err.get("message")
                    or ev.get("message")
                    or "generation failed",
                    "type": "server_error",
                    "code": err.get("code") or ev.get("code"),
                }
            }
            out.append(f"data: {json.dumps(body)}\n\n".encode())
            out.append(b"data: [DONE]\n\n")
            self.finished = True
        return out


async def chat_with_web_search(req, messages: list[dict], request):
    """Run the shared hosted-tool loop and return a chat-shaped response."""
    from fastapi import HTTPException

    from .responses_loop import create_with_server_tools_responses

    if req.n != 1:
        raise HTTPException(400, "web_search_options does not support n > 1")
    rreq = to_responses_request(req, messages, web_search=wants_web_search(req))
    resp = await create_with_server_tools_responses(rreq, request, allow_approval=False)
    if not req.stream:
        if not isinstance(resp, JSONResponse) or resp.status_code != 200:
            return resp
        return JSONResponse(
            completion_from_response(json.loads(bytes(resp.body)), req.model)
        )
    if not isinstance(resp, StreamingResponse):
        return resp
    inner = resp.body_iterator
    include_usage = bool(req.stream_options and req.stream_options.include_usage)
    writer = _ChunkWriter(req.model, include_usage)

    async def gen():
        framer = SSEFramer()
        try:
            async for piece in inner:
                for frame in framer.feed(piece):
                    data = frame.data.strip()
                    if not data or data == "[DONE]":
                        continue
                    try:
                        ev = json.loads(data)
                    except ValueError:
                        continue
                    if isinstance(ev, dict):
                        for b in writer.feed(ev):
                            yield b
        finally:
            close = getattr(inner, "aclose", None)
            if close is not None:
                await close()
        if not writer.finished:
            yield b'data: {"error": {"message": "stream ended early", "type": "server_error"}}\n\n'
            yield b"data: [DONE]\n\n"

    resp.body_iterator = gen()
    return resp
