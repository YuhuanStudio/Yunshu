"""The chat REPL's wire side: one streamed ``/v1/chat/completions`` call turned into typed events.

No rendering and no state here, so the REPL, the tests and a fake server all see the same shape.
Closing the generator (Ctrl-C, ``close()``) closes the connection, which is what makes the server stop
generating; ``cancel`` additionally names the request to ``/v1/cancel`` so it stops at once.
"""

from __future__ import annotations

import contextlib
import json
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import httpx

from ._client import _detail, http_kwargs
from ._output import auth_headers


class ChatError(Exception):
    """The server refused the turn (``status`` > 0) or could not be reached (``status`` 0, ``connect``)."""

    def __init__(self, message: str, status: int = 0, *, connect: bool = False):
        super().__init__(message)
        self.status = status
        self.connect = connect


@dataclass
class ToolCall:
    index: int
    id: str = ""
    name: str = ""
    arguments: str = ""

    def as_message(self) -> dict[str, Any]:
        return {
            "id": self.id or f"call_{self.index}",
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments or "{}"},
        }


@dataclass
class Turn:
    """What one request produced; filled while the events are consumed."""

    request_id: str = ""
    content: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    stats: dict[str, Any] = field(
        default_factory=dict
    )  # the server's ``x_yunshu`` block
    t_start: float = field(default_factory=time.perf_counter)
    t_first: float | None = None  # first content or reasoning token, client clock
    t_end: float | None = None

    def client_ttft(self) -> float | None:
        return None if self.t_first is None else self.t_first - self.t_start


def _stats_of(chunk: dict[str, Any]) -> dict[str, Any]:
    ext = chunk.get("x_yunshu")
    if not isinstance(ext, dict):
        ext = (chunk.get("usage") or {}).get("x_yunshu")
    return ext if isinstance(ext, dict) else {}


def _apply(turn: Turn, chunk: dict[str, Any]) -> Iterator[tuple[str, str]]:
    """Fold one parsed chunk into ``turn``; yield ``("reasoning" | "content", text)`` for visible deltas."""
    turn.request_id = turn.request_id or str(chunk.get("id") or "")
    if isinstance(chunk.get("usage"), dict):
        turn.usage = chunk["usage"]
    stats = _stats_of(chunk)
    if stats:
        turn.stats = stats
    choices = chunk.get("choices") or []
    if not choices:
        return
    choice = choices[0]
    delta = choice.get("delta") or choice.get("message") or {}
    if choice.get("finish_reason"):
        turn.finish_reason = choice["finish_reason"]
    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
    if reasoning:
        turn.reasoning += reasoning
        yield "reasoning", reasoning
    content = delta.get("content")
    if content:
        turn.content += content
        yield "content", content
    for tc in delta.get("tool_calls") or []:
        i = int(tc.get("index", len(turn.tool_calls)))
        while len(turn.tool_calls) <= i:
            turn.tool_calls.append(ToolCall(len(turn.tool_calls)))
        call = turn.tool_calls[i]
        fn = tc.get("function") or {}
        call.id = tc.get("id") or call.id
        call.name += fn.get("name") or ""
        call.arguments += fn.get("arguments") or ""
        yield "tool", ""


def stream_turn(
    url: str, payload: dict[str, Any], turn: Turn
) -> Iterator[tuple[str, str]]:
    """POST the request and yield ``(kind, text)`` events (``reasoning``, ``content``, ``tool``).

    ``turn`` accumulates the whole answer, so a caller that stops early (Ctrl-C) still has the partial text."""
    body = {**payload, "stream": True, "stream_options": {"include_usage": True}}
    try:
        with httpx.stream(
            "POST",
            f"{url.rstrip('/')}/v1/chat/completions",
            json=body,
            headers=auth_headers(url),
            timeout=httpx.Timeout(10.0, read=600.0),
            **http_kwargs(url),
        ) as resp:
            if resp.status_code != 200:
                resp.read()
                raise ChatError(_detail(resp), resp.status_code)
            for line in resp.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if isinstance(chunk.get("error"), dict):
                    raise ChatError(
                        str(chunk["error"].get("message") or chunk["error"])
                    )
                for ev in _apply(turn, chunk):
                    if turn.t_first is None:
                        turn.t_first = time.perf_counter()
                    yield ev
            else:
                raise ChatError(
                    "the server closed the stream without the [DONE] end mark"
                )
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        raise ChatError(f"cannot connect to {url}", connect=True) from exc
    except httpx.RemoteProtocolError as exc:
        raise ChatError(f"the server closed the stream: {exc}") from exc
    except httpx.ReadTimeout as exc:
        raise ChatError("the server stopped answering (read timeout)") from exc
    except httpx.HTTPError as exc:  # a reset connection, a killed server
        raise ChatError(f"the connection was lost: {exc}") from exc
    finally:
        turn.t_end = time.perf_counter()


def complete_turn(url: str, payload: dict[str, Any], turn: Turn) -> None:
    """The non-streaming call (``--no-stream``): fills ``turn`` from one JSON answer."""
    try:
        resp = httpx.post(
            f"{url.rstrip('/')}/v1/chat/completions",
            json={**payload, "stream": False},
            headers=auth_headers(url),
            timeout=600,
            **http_kwargs(url),
        )
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        raise ChatError(f"cannot connect to {url}", connect=True) from exc
    except httpx.HTTPError as exc:
        raise ChatError(f"request failed: {exc}") from exc
    turn.t_end = time.perf_counter()
    if resp.status_code != 200:
        raise ChatError(_detail(resp), resp.status_code)
    for _ in _apply(turn, resp.json()):
        pass


def cancel_request(url: str, request_id: str) -> None:
    """Best effort: tell the server to stop this generation now (closing the stream does it within a second)."""
    if not request_id:
        return
    with contextlib.suppress(httpx.HTTPError):
        httpx.post(
            f"{url.rstrip('/')}/v1/cancel",
            json={"request_id": request_id},
            headers=auth_headers(url),
            timeout=3,
            **http_kwargs(url),
        )
