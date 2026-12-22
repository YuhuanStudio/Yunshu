"""The class of a request: ``interactive`` (the default) or ``background``.

A client can only lower itself: its API key is marked ``class: background``, or it sends
``X-Yunshu-Class: background``. The Batch API worker and the evals runner send the header on every line. Background
rows run only while no interactive request is present, give their memory up to one that needs it, and are never
refused for being many (``serving/work_scheduler.py`` has the rule).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

import httpx

from yunshu_engine.request_tracker import current_priority, current_request_info
from yunshu_engine.serving.work_scheduler import POLICY, PRESENCE

from .middleware.disconnect import SCOPE_KEY
from .modality_metrics import MODALITY_PATHS

CLASS_HEADER = "X-Yunshu-Class"
BACKGROUND = {CLASS_HEADER: "background"}
_HEADER = CLASS_HEADER.lower().encode()
_IDLE_POLL_S = 0.05


def header_class(raw: bytes | None) -> str | None:
    """The class named by the header value, None when absent. ValueError (the message for the client) when unknown."""
    if raw is None:
        return None
    value = raw.decode("latin-1").strip().lower()
    if value not in POLICY.CLASSES:
        raise ValueError(
            f"{CLASS_HEADER} must be one of {', '.join(POLICY.CLASSES)}, got {value[:40]!r}"
        )
    return value


def says_background(raw: bytes | None) -> bool:
    try:
        return header_class(raw) == "background"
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
            named = header_class(dict(scope.get("headers") or []).get(_HEADER))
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


def _come_back_later(response: httpx.Response) -> bool:
    """The server is busy, paused or restarting, or the key's own requests fill its concurrency quota. A daily quota
    (429) is an answer, not a wait."""
    if response.status_code == 503:
        return "retry-after" in response.headers
    return response.status_code == 429 and "max_concurrent" in response.text


async def post_background(
    client: httpx.AsyncClient,
    url: str,
    body: dict,
    give_up: Callable[[], bool] = lambda: False,
) -> httpx.Response:
    """POST ``body`` as background work: a retryable refusal is waited out until ``give_up()``."""
    response = await client.post(url, json=body)
    while _come_back_later(response) and not give_up():
        await asyncio.sleep(min(float(response.headers.get("retry-after", "1")), 30.0))
        response = await client.post(url, json=body)
    return response
