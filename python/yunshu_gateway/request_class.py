"""The class of a request: ``interactive`` (the default) or ``background``.

A client can only lower itself: its API key is marked ``class: background``, or it sends
``X-Yunshu-Class: background``. The Batch API worker and the evals runner send the header on every line. Background
rows run only while no interactive request is present and give their memory up to one that needs it (``serving/work_scheduler.py`` has the rule).
"""

from __future__ import annotations

import asyncio

import httpx

from yunshu_engine.request_tracker import current_priority, current_request_info
from yunshu_engine.serving.work_scheduler import POLICY, PRESENCE

from .middleware.disconnect import SCOPE_KEY
from .modality_metrics import MODALITY_PATHS

CLASS_HEADER = "X-Yunshu-Class"
BACKGROUND = {CLASS_HEADER: "background"}
_HEADER = CLASS_HEADER.lower().encode()
# Claude Code (after 2.1.336) names its requests ``main`` or ``subagent``. A hint about the order only: the main conversation waits
# for its subagents, so they are interactive work that is never paused. Any other value says nothing.
_CLAUDE_CODE_HEADER = b"x-claude-code-request-class"
_IDLE_POLL_S = 0.05
_RETRY_MIN_S = 1.0


def named_class(headers: dict[bytes, bytes]) -> str | None:
    """The class the request's header names, None when absent. ValueError (the message for the client) when unknown."""
    raw = headers.get(_HEADER)
    if raw is None:
        return None
    value = raw.decode("latin-1").strip().lower()
    if value not in POLICY.CLASSES:
        raise ValueError(
            f"{CLASS_HEADER} must be one of {', '.join(POLICY.CLASSES)}, got {value[:40]!r}"
        )
    return value


def is_subagent(headers: dict[bytes, bytes]) -> bool:
    """The client says a subagent sent it; a class the user names goes before the client's hint."""
    hint = headers.get(_CLAUDE_CODE_HEADER, b"").strip().lower()
    return hint == b"subagent" and _HEADER not in headers


def says_background(headers: dict[bytes, bytes]) -> bool:
    try:
        return named_class(headers) == "background"
    except ValueError:
        return False


class RequestClassMiddleware:
    """Inside the auth layer (the key decides): stamps the class on the request record, and counts an interactive
    request as present until its response ends."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        from .x_yunshu import TRACKED_PATHS, RequestInfo, queue_snapshot

        path = scope.get("path", "")
        text = path in TRACKED_PATHS
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or not (text or path in MODALITY_PATHS)
        ):
            await self.app(scope, receive, send)
            return
        try:
            headers = dict(scope.get("headers") or [])
            named = named_class(headers)
        except ValueError as exc:
            from .error_envelope import format_error_response

            response = format_error_response(path, str(exc), 400, code="invalid_class")
            await response(scope, receive, send)
            return
        principal = (scope.get("state") or {}).get("principal")
        reason = (
            "key"
            if getattr(principal, "background", False)
            else "header"
            if named == "background"
            else None
        )
        info = current_request_info.get()
        info = info if isinstance(info, RequestInfo) else None
        if reason is None:
            with PRESENCE.enter() as held:
                if info is not None:
                    info.presence = held
                    info.subagent = is_subagent(headers)
                await self.app(scope, receive, send)
            return
        if info is not None:
            info.lower_to_background(reason)
            info.queue_position, info.queue_est_wait_ms = queue_snapshot(info)
        token = current_priority.set(POLICY.BACKGROUND_PRIORITY)
        try:
            if not text:
                # a text row waits in its model's queue (and reports it); other modalities have no queue to wait in
                await _until_idle(scope.get(SCOPE_KEY))
            await self.app(scope, receive, send)
        finally:
            current_priority.reset(token)


async def _until_idle(gone: asyncio.Event | None) -> None:
    while PRESENCE.interactive_present() and not (gone is not None and gone.is_set()):
        await asyncio.sleep(_IDLE_POLL_S)


def retry_delay(resp: httpx.Response) -> float | None:
    """How long to wait before sending the same background request again; None when this answer is final.
    Retried: a full queue, the key at its concurrency limit (its own live requests; daily quotas fail the
    line), and a 503 / 529 with Retry-After (serving paused, model loading, memory held)."""
    after = resp.headers.get("retry-after")
    if resp.status_code == 429 and (
        "max_concurrent" in resp.text or "queue_full" in resp.text
    ):
        after = after or "1"
    elif resp.status_code not in (503, 529):
        return None
    try:
        return None if after is None else min(max(float(after), 0.0), 60.0)
    except ValueError:
        return None


async def post_background(
    client: httpx.AsyncClient, url: str, body: dict
) -> httpx.Response:
    """POST ``body`` as background work: a retryable refusal is waited out."""
    while True:
        response = await client.post(url, json=body)
        if (delay := retry_delay(response)) is None:
            return response
        await asyncio.sleep(max(delay, _RETRY_MIN_S))
