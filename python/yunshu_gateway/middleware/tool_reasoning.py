"""Bounded tool-loop reasoning continuity, including clients that rename call IDs.

In a conversation with tools every finished reply keeps its reasoning, the closing text answer as much as the calls:
a turn replayed with an empty think block is a turn the model reads as one that did not think, and a prompt that no
longer matches what was generated.

Only complete successful replies are retained. Keys include the authenticated caller, its
``cache_salt``, model, tools and entire visible history, with IDs removed and JSON arguments
canonicalized. An explicit reasoning field (even empty) always wins. A request with the cache store
off leaves nothing behind. No disk persistence. The restored body is what the route reads, so the
engine's view of whether the client sends reasoning back is that of the prompt it renders.

Chat, Messages and Responses; the server-tool loops keep their own rounds' reasoning.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from collections import OrderedDict

from yunshu_common.big_text import compact, compacted, dump_body
from yunshu_engine.sse_frames import SSEFramer

from ..x_yunshu import CACHE_STORE_HEADER, cache_store_off
from .body import (
    BODY_KEY,
    ClientDisconnected,
    outline_of,
    read_body,
    replay_receive,
)

# A chat body can only carry tool history if one of these literal keys/values is present
# (a JSON escape could spell them differently, so an escape forces the full parse).
_TOOL_MARKERS = (b'"tools"', b'"tool_calls"', b'"tool_use"', b'"function_call"')


# how a reply ends when it is whole (chat finish reasons, Messages stop reasons); a cut one is never kept
_WHOLE = ("tool_calls", "stop", "tool_use", "end_turn", "stop_sequence")


def _may_carry_tools(raw: bytes) -> bool:
    return any(marker in raw for marker in _TOOL_MARKERS) or b"\\u" in raw


def _canonical_message(message):
    """Canonical copy of one message; the caller's dict and nested lists are not mutated."""
    m = {
        k: v
        for k, v in message.items()
        if k not in ("reasoning", "reasoning_content", "tool_call_id", "id")
    }
    if m.get("role") == "assistant":
        m["content"] = m.get("content") or ""
    if not m.get("tool_calls"):
        m.pop(
            "tool_calls", None
        )  # a streamed text reply holds an empty list no client sends back
    else:
        calls = []
        for call in m["tool_calls"]:
            c = {k: v for k, v in call.items() if k != "id"}
            fn = c.get("function", {})
            args = fn.get("arguments")
            if isinstance(args, str):
                with contextlib.suppress(ValueError):
                    c["function"] = {**fn, "arguments": json.loads(args or "{}")}
            calls.append(c)
        m["tool_calls"] = calls
    if isinstance(m.get("content"), list):
        blocks = []
        for b in m["content"]:
            if b.get("type") in ("thinking", "redacted_thinking"):
                continue
            if b.get("type") == "text" and not b.get("text"):
                continue  # a streamed reply can hold an empty block no client sends back
            if b.get("type") in ("tool_use", "tool_result"):
                b = {k: v for k, v in b.items() if k not in ("id", "tool_use_id")}
            blocks.append(b)
        m["content"] = blocks
    return m


def _response_messages(items) -> list[tuple[int, dict]]:
    """Responses input / output items as ``(item index, chat message)``; reasoning items are left
    out, and consecutive function calls are one assistant turn, indexed at its first call."""
    if isinstance(items, str):
        return [(0, {"role": "user", "content": items})]
    out: list[tuple[int, dict]] = []
    for i, item in enumerate(items):
        kind = item.get("type") or "message"
        if kind == "reasoning":
            continue
        if kind == "function_call":
            call = {
                "type": "function",
                "function": {
                    "name": item.get("name"),
                    "arguments": item.get("arguments"),
                },
            }
            if out and out[-1][1].get("tool_calls"):
                out[-1][1]["tool_calls"].append(call)
            else:
                out.append((i, {"role": "assistant", "tool_calls": [call]}))
        elif kind == "message":
            content = item.get("content")
            if isinstance(content, list) and all("text" in p for p in content):
                content = "".join(p["text"] for p in content)
            out.append((i, {"role": item.get("role"), "content": content}))
        elif kind == "function_call_output":
            out.append((i, {"role": "tool", "content": item.get("output")}))
        else:
            out.append((i, {k: v for k, v in item.items() if k != "id"}))
    return out


def _identity_head(body, caller, memo=None) -> bytes:
    # The bytes json.dumps([caller, model, system, tools, [...]]) starts with; messages
    # follow one by one, so each prefix's digest extends the previous one (no re-dump).
    head = json.dumps(
        [
            caller,
            body.get("model"),
            *compact([body.get("system"), body.get("tools")], memo),
            [],
        ],
        sort_keys=True,
        ensure_ascii=False,
    )
    return head[:-3].encode() + b"["


def _message_piece(message, first: bool, memo=None) -> bytes:
    # a picture stands in it by its digest; ``memo`` holds those of one request
    message = compact(_canonical_message(message), memo)
    text = json.dumps(message, sort_keys=True, ensure_ascii=False)
    return (text if first else ", " + text).encode()


class ToolReasoningCache:
    def __init__(self, entries=256, max_bytes=8 * 1024 * 1024):
        self.entries, self.max_bytes = entries, max_bytes
        self.data: OrderedDict[str, str] = OrderedDict()
        self.size = 0

    @staticmethod
    def key(body, messages, caller, memo=None):
        digest = hashlib.sha256(_identity_head(body, caller, memo))
        for i, message in enumerate(messages):
            digest.update(_message_piece(message, i == 0, memo))
        digest.update(b"]]")
        return digest.hexdigest()

    def remember(self, body, message, reasoning, caller, memo=None):
        if not reasoning or not isinstance(reasoning, str):
            return
        key = self.key(body, [*body["messages"], message], caller, memo)
        # Identical visible trajectories with different hidden reasoning are ambiguous.
        if key in self.data and self.data[key] != reasoning:
            reasoning = ""
        previous = self.data.pop(key, "")
        self.size -= len(previous.encode())
        if len(reasoning.encode()) > self.max_bytes:
            return
        self.data[key] = reasoning
        self.size += len(reasoning.encode())
        while len(self.data) > self.entries or self.size > self.max_bytes:
            _, old = self.data.popitem(last=False)
            self.size -= len(old.encode())

    def remember_response(self, body, output, caller, memo=None):
        """Keep the reasoning items' text of a Responses reply that ends in function calls."""
        if body.get("previous_response_id"):
            return  # the stored chain replays it
        reasoning = "\n".join(
            part.get("text", "")
            for item in output
            if item.get("type") == "reasoning"
            for part in item.get("summary") or []
        )
        history = [m for _i, m in _response_messages(body.get("input") or [])]
        reply = [m for _i, m in _response_messages(output)]
        if reply and reply[-1].get("role") == "assistant":
            self.remember(
                {**body, "messages": [*history, *reply[:-1]]},
                reply[-1],
                reasoning,
                caller,
                memo,
            )

    def restore_response(self, body, caller, memo=None):
        """A Responses body whose replayed calls get their reasoning item back."""
        items = body.get("input")
        if not isinstance(items, list) or body.get("previous_response_id"):
            return body
        digest = hashlib.sha256(_identity_head(body, caller, memo))
        add: dict[int, str] = {}
        for n, (i, message) in enumerate(_response_messages(items)):
            digest.update(_message_piece(message, n == 0, memo))
            if message.get("role") != "assistant":
                continue
            if i and (items[i - 1].get("type") == "reasoning"):
                continue
            prefix = digest.copy()
            prefix.update(b"]]")
            if found := self.data.get(prefix.hexdigest()):
                add[i] = found
        if not add:
            return body
        out = []
        for i, item in enumerate(items):
            if i in add:
                out.append(
                    {
                        "type": "reasoning",
                        "summary": [{"type": "summary_text", "text": add[i]}],
                    }
                )
            out.append(item)
        return {**body, "input": out}

    def restore(self, body, caller, memo=None):
        """The body with cached reasoning added; the same object when nothing was added."""
        messages = body.get("messages", [])
        digest = hashlib.sha256(_identity_head(body, caller, memo))
        out = None
        for i, message in enumerate(messages):
            digest.update(_message_piece(message, i == 0, memo))
            if message.get("role") != "assistant":
                continue
            content = message.get("content")
            anthropic = isinstance(content, list)
            explicit = (
                message.get("reasoning_content") is not None
                or message.get("reasoning") is not None
                or (
                    anthropic
                    and any(
                        b.get("type") in ("thinking", "redacted_thinking")
                        for b in content
                    )
                )
            )
            if explicit:
                continue
            prefix = digest.copy()
            prefix.update(b"]]")
            key = prefix.hexdigest()
            reasoning = self.data.get(key)
            if reasoning:
                self.data.move_to_end(key)
                if out is None:
                    out = {**body, "messages": list(messages)}
                new = dict(message)
                if anthropic:
                    new["content"] = [
                        {"type": "thinking", "thinking": reasoning},
                        *content,
                    ]
                else:
                    new["reasoning_content"] = reasoning
                out["messages"][i] = new
        return body if out is None else out


class StreamFold:
    """Folds an SSE response into the assistant message(s) it carries, one chunk at a time.

    Chat chunks and Anthropic events are applied as their frames complete; text and tool arguments
    accumulate in lists, so a whole response costs O(bytes) and nothing is left to do at the end."""

    def __init__(self) -> None:
        self.framer = SSEFramer()
        self.dead = False  # a malformed event: the response never populates the cache
        self.kind: str | None = None
        self.choices: dict = {}
        self.finished: set = set()
        self.blocks: dict = {}
        self.parts: dict = {}
        self.complete = False
        self.stopped = False

    def feed(self, chunk: bytes) -> None:
        if self.dead:
            return
        try:
            for frame in self.framer.feed(chunk):
                if frame.data and frame.data != "[DONE]":
                    self._event(json.loads(frame.data))
        except (ValueError, KeyError, TypeError, AttributeError):
            self.dead = True

    def _event(self, event) -> None:
        if self.kind is None:
            self.kind = "chat" if "choices" in event else "messages"
        if self.kind == "chat":
            for choice in event.get("choices", []):
                index = choice.get("index", 0)
                m = self.choices.setdefault(
                    index,
                    {
                        "role": "assistant",
                        "content": [],
                        "reasoning_content": [],
                        "tool_calls": [],
                    },
                )
                delta = choice.get("delta", {})
                m["content"].append(delta.get("content") or "")
                m["reasoning_content"].append(
                    delta.get("reasoning_content") or delta.get("reasoning") or ""
                )
                for tc in delta.get("tool_calls") or []:
                    i = tc.get("index", 0)
                    while len(m["tool_calls"]) <= i:
                        m["tool_calls"].append(
                            {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": []},
                            }
                        )
                    call = m["tool_calls"][i]
                    call["id"] += tc.get("id") or ""
                    fn = tc.get("function", {})
                    call["function"]["name"] += fn.get("name") or ""
                    call["function"]["arguments"].append(fn.get("arguments") or "")
                if choice.get("finish_reason") in _WHOLE:
                    self.finished.add(index)
            return
        t = event.get("type")
        if t == "content_block_start":
            self.blocks[event["index"]] = event["content_block"]
        elif t == "content_block_delta":
            self.blocks[event["index"]]  # KeyError on a delta before its block start
            d = event["delta"]
            for src, dst in (
                ("thinking", "thinking"),
                ("text", "text"),
                ("partial_json", "_json"),
            ):
                if src in d:
                    self.parts.setdefault((event["index"], dst), []).append(d[src])
        elif t == "message_delta":
            self.complete = event.get("delta", {}).get("stop_reason") in _WHOLE
        elif t == "message_stop":
            self.stopped = True

    def finish(self):
        """``(kind, state)`` once the stream is complete and well formed, else None."""
        if self.dead:
            return None
        try:
            # an unterminated last frame still counts
            for frame in self.framer.feed(b"\n\n"):
                if frame.data and frame.data != "[DONE]":
                    self._event(json.loads(frame.data))
        except (ValueError, KeyError, TypeError, AttributeError):
            return None
        if self.kind is None:
            return None
        if self.kind == "chat":
            for m in self.choices.values():
                m["content"] = "".join(m["content"])
                m["reasoning_content"] = "".join(m["reasoning_content"])
                for call in m["tool_calls"]:
                    call["function"]["arguments"] = "".join(
                        call["function"]["arguments"]
                    )
            return "chat", {"choices": self.choices, "finished": self.finished}
        for (index, dst), parts in self.parts.items():
            b = self.blocks[index]
            b[dst] = b.get(dst, "") + "".join(parts)
        return "messages", {
            "blocks": self.blocks,
            "complete": self.complete,
            "stopped": self.stopped,
        }


class ToolReasoningMiddleware:
    def __init__(self, app):
        self.app = app
        self.cache = ToolReasoningCache()
        import weakref

        from ..memory_ledger import register_host_structure

        ref = weakref.ref(self.cache)

        def probe():
            c = ref()
            return (
                None
                if c is None
                else {
                    "entries": len(c.data),
                    "max_entries": c.entries,
                    "bytes": c.size,
                    "max_bytes": c.max_bytes,
                }
            )

        register_host_structure("tool_reasoning_cache", probe)

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or scope.get("path")
            not in ("/v1/chat/completions", "/v1/messages", "/v1/responses")
        ):
            return await self.app(scope, receive, send)
        wire_receive = receive
        try:
            raw, receive = await read_body(scope, receive)
        except ClientDisconnected:
            return
        memo: dict = {}  # digests of this request's pictures, for its key now and at the end
        try:
            outline = outline_of(scope, raw)
            if not _may_carry_tools(outline.skeleton):
                raise ValueError("tool-free request")
            original = outline.parse()
            responses = scope["path"] == "/v1/responses"
            if not isinstance(original, dict) or not (
                responses or isinstance(original.get("messages"), list)
            ):
                raise ValueError("not a chat request")
            has_tools = original.get("tools") or any(
                isinstance(m, dict)
                and (
                    m.get("tool_calls")
                    or (
                        isinstance(m.get("content"), list)
                        and any(
                            isinstance(b, dict) and b.get("type") == "tool_use"
                            for b in m["content"]
                        )
                    )
                )
                for m in original.get("messages") or []
            )
            if not has_tools:
                raise ValueError("tool-free request")
            headers = dict(scope.get("headers", []))
            salt = str(original.get("cache_salt") or "")
            caller = hashlib.sha256(
                headers.get(b"authorization", b"")
                + b"\0"
                + headers.get(b"x-api-key", b"")
                + (b"\0" + salt.encode() if salt else b"")
            ).hexdigest()
            store = not cache_store_off(
                headers.get(CACHE_STORE_HEADER.lower().encode())
            )
            await compacted(original, memo)
            body = (
                self.cache.restore_response(original, caller, memo)
                if responses
                else self.cache.restore(original, caller, memo)
            )
            if body is not original:
                raw = dump_body(body)
            # Request size accounting must see the rewritten size.
            scope = dict(
                scope,
                headers=[
                    (k, v)
                    for k, v in scope.get("headers", [])
                    if k != b"content-length"
                ]
                + [(b"content-length", str(len(raw)).encode())],
            )
        except (ValueError, TypeError, AttributeError, RecursionError):
            body = None
        # Observing bytes must never delay or change the streamed response. A bounded
        # capture keeps failures/cancelled streams out and avoids unbounded buffering.
        response = bytearray()
        fold = StreamFold() if body and body.get("stream") else None
        seen = 0
        status = 0
        capture = True

        async def observe(event):
            nonlocal status, capture, seen
            if event["type"] == "http.response.start":
                status = event["status"]
            elif (
                event["type"] == "http.response.body"
                and body
                and store
                and status == 200
            ):
                chunk = event.get("body", b"")
                if capture:
                    seen += len(chunk)
                    if fold is not None and not responses:
                        # frames are folded as they arrive; only the folded state is kept
                        fold.feed(chunk)
                    else:
                        response.extend(chunk)
                if seen > self.cache.max_bytes:
                    capture = False
                    response.clear()
                if capture and not event.get("more_body"):
                    if responses:
                        self._remember_items(body, bytes(response), caller, memo)
                    elif fold is not None:
                        self._remember_stream(body, fold, caller, memo)
                    else:
                        self._remember_response(body, bytes(response), caller, memo)
            await send(event)

        scope[BODY_KEY] = raw
        await self.app(scope, replay_receive(raw, wire_receive), observe)

    def _remember_items(self, body, raw, caller, memo):
        try:
            if body.get("stream"):
                for frame in SSEFramer().feed(raw + b"\n\n"):
                    if frame.data and frame.data != "[DONE]":
                        event = json.loads(frame.data)
                        if event.get("type") == "response.completed":
                            output = event["response"]["output"]
                            self.cache.remember_response(body, output, caller, memo)
                return
            result = json.loads(raw)
            if result.get("status") == "completed":
                self.cache.remember_response(body, result["output"], caller, memo)
        except (ValueError, KeyError, TypeError, AttributeError):
            return  # malformed/incomplete responses never populate the cache

    def _remember_stream(self, body, fold, caller, memo):
        try:
            result = fold.finish()
            if result is None:
                return
            kind, state = result
            if kind == "chat":
                for index in state["finished"]:
                    m = state["choices"][index]
                    self.cache.remember(body, m, m["reasoning_content"], caller, memo)
            elif state["complete"] and state["stopped"]:
                blocks = state["blocks"]
                for b in blocks.values():
                    if "_json" in b:
                        b["input"] = json.loads(b.pop("_json"))
                m = {"role": "assistant", "content": list(blocks.values())}
                r = "\n".join(
                    b.get("thinking", "")
                    for b in blocks.values()
                    if b.get("type") == "thinking"
                )
                self.cache.remember(body, m, r, caller, memo)
        except (ValueError, KeyError, TypeError, AttributeError):
            return  # malformed/incomplete responses never populate the cache

    def _remember_response(self, body, raw, caller, memo):
        try:
            text = raw.decode()
            if not body.get("stream"):
                result = json.loads(text)
                if "choices" in result:
                    for choice in result["choices"]:
                        m = choice["message"]
                        if m.get("tool_calls") or choice.get("finish_reason") in _WHOLE:
                            self.cache.remember(
                                body,
                                m,
                                m.get("reasoning_content") or m.get("reasoning"),
                                caller,
                                memo,
                            )
                elif result.get("stop_reason") in _WHOLE:
                    m = {"role": "assistant", "content": result["content"]}
                    r = "\n".join(
                        b.get("thinking", "")
                        for b in m["content"]
                        if b.get("type") == "thinking"
                    )
                    self.cache.remember(body, m, r, caller, memo)
                return
            fold = StreamFold()
            fold.feed(text.encode())
            self._remember_stream(body, fold, caller, memo)
        except (ValueError, KeyError, TypeError, AttributeError):
            return  # malformed/incomplete responses never populate the cache
