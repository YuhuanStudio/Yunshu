"""Gateway guards: request-size limit, active-request counting, profile-capture and shutdown gates."""

import asyncio
import logging
import time

from fastapi.responses import JSONResponse

from .error_envelope import ANTHROPIC_PATHS
from .health import ServerState
from .middleware.body import BodyTooLarge, ClientDisconnected, read_body
from .middleware.disconnect import SCOPE_KEY as CLIENT_GONE_KEY

logger = logging.getLogger(__name__)

#: ``_wait_out_pause`` answers this very dict when the client left while the request was held
CLIENT_GONE: dict = {}


class ActiveRequests:
    """Count of in-flight inference requests; shutdown drains it and the sleep guard reads it."""

    def __init__(self) -> None:
        self.count = 0
        self.drained: asyncio.Event | None = None

    def reset(self) -> None:
        self.count = 0
        self.drained = asyncio.Event()

    def _gauge(self) -> None:
        try:
            from .middleware.prometheus_exporter import get_prometheus_metrics

            get_prometheus_metrics().set_gauge(
                "gateway_active_requests", float(self.count)
            )
        except Exception:
            pass

    def enter(self) -> None:
        self.count += 1
        self._gauge()

    def leave(self) -> None:
        self.count -= 1
        self._gauge()
        if self.count == 0 and self.drained is not None:
            self.drained.set()


active = ActiveRequests()

INFERENCE_PATHS = (
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/embeddings",
    "/v1/messages",
    "/v1/responses",
    "/v1/audio/speech",
    "/v1/audio/transcriptions",
    "/v1/images/generations",
    "/v1/images/edits",
    "/v1/images/variations",
    # these ALSO hit an engine but were missing from the active-request
    # counter the sleep guard relies on (sleep could tear the model out from under
    # an in-flight one). The sleep guard now ALSO consults engine.has_active_requests
    # as the source of truth, but keep this list complete so the counter is accurate.
    "/v1/score",
    "/v1/rerank",
    "/v1/pooling",
    "/v1/classify",
    "/v1/ocr",
    "/v1/audio/translations",
    "/v1/audio/speech/stream",
    # Ollama generation / embedding routes
    "/api/chat",
    "/api/generate",
    "/api/embed",
    "/api/embeddings",
)


def is_inference_path(path: str) -> bool:
    """Gemini names the model and the action in one segment: /v1beta/models/<id>:<action>."""
    if path.startswith("/v1beta/models/"):
        return path.endswith(
            (":generateContent", ":streamGenerateContent", ":countTokens")
        )
    return path in INFERENCE_PATHS


def _native_error(path: str, status: int, msg: str, code: str) -> JSONResponse | None:
    """The refusal in the dialect of a protocol with its own error shape (None: OpenAI shape)."""
    if path.startswith("/tavily/"):
        return JSONResponse(status_code=status, content={"detail": {"error": msg}})
    if path in ANTHROPIC_PATHS:
        return JSONResponse(
            status_code=status,
            content={
                "type": "error",
                "error": {"type": "invalid_request_error", "message": msg},
            },
        )
    if path.startswith("/v1beta/"):
        return JSONResponse(
            status_code=status,
            content={
                "error": {"code": status, "message": msg, "status": "INVALID_ARGUMENT"}
            },
        )
    if path.startswith("/api/"):
        return JSONResponse(status_code=status, content={"error": msg})
    return None


def _refusal(path: str, status: int, msg: str, code: str) -> JSONResponse:
    native = _native_error(path, status, msg, code)
    if native is not None:
        return native
    return JSONResponse(
        status_code=status,
        content={
            "error": {"message": msg, "type": "invalid_request_error", "code": code}
        },
    )


def _bad_content_length(path: str, content_length: str) -> JSONResponse:
    # Fail closed: a malformed / negative Content-Length cannot be bounded.
    return _refusal(
        path,
        400,
        f"Invalid Content-Length header: {content_length!r}",
        "invalid_content_length",
    )


def _too_large(path: str, size: int | str, max_size: int) -> JSONResponse:
    if path.startswith("/tavily/"):
        return _refusal(path, 413, "Request body too large", "request_too_large")
    return _refusal(
        path,
        413,
        f"Request body too large: {size} bytes (max {max_size})",
        "request_too_large",
    )


def _shutdown_response(path: str) -> JSONResponse:
    if path in ANTHROPIC_PATHS:
        return JSONResponse(
            status_code=503,
            content={
                "type": "error",
                "error": {
                    "type": "overloaded_error",
                    "message": "Server is shutting down",
                },
            },
            headers={"Retry-After": "5"},
        )
    return JSONResponse(
        status_code=503,
        content={
            "error": {
                "message": "Server is shutting down",
                "type": "server_error",
                "code": "shutdown_in_progress",
            }
        },
        headers={"Retry-After": "5"},
    )


def paused_response(path: str, reason: str, retry_after_s: int) -> JSONResponse:
    """503 + Retry-After for inference while serving is paused (``ModelManager.pause_serving``), in the caller's dialect."""
    msg = f"Serving is paused for maintenance ({reason}); retry later"
    # Claude Code gives up at once on a longer wait; the body keeps the real estimate.
    headers = {"Retry-After": str(min(retry_after_s, 60))}
    if path in ANTHROPIC_PATHS:
        return JSONResponse(
            status_code=503,
            content={
                "type": "error",
                "error": {"type": "overloaded_error", "message": msg},
            },
            headers=headers,
        )
    native = _native_error(path, 503, msg, "serving_paused")
    if native is not None:
        native.headers.update(headers)
        return native
    return JSONResponse(
        status_code=503,
        content={
            "error": {
                "message": msg,
                "type": "server_error",
                "code": "serving_paused",
                "x_yunshu": {
                    "reason": "serving_paused",
                    "retry_after_s": retry_after_s,
                },
            }
        },
        headers=headers,
    )


def _manager(app):
    registry = getattr(app.state, "registry", None)
    return getattr(registry, "model_manager", None) if registry is not None else None


PAUSE_POLL_S = 0.05  # how soon a held request goes on after the pause has ended


async def _wait_out_pause(
    app, background: bool = False, scope: dict | None = None
) -> dict | None:
    """The pause that refuses this request, or None when it may go on. A pause with ``wait_s`` holds the request
    until serving is back, for that long at most; the count of held ones is what ends such a pause. A request that calls
    itself background is held to the end of the pause and not counted: nobody waits for it, so it ends no pause.

    How long it was held is written to ``scope["state"]["paused_s"]`` (the same dict the tracking
    middleware keeps as ``RequestInfo.scope_state``): a request that waited out a maintenance window
    says so in its own log row instead of showing the wait as unexplained time before its first
    token (one served background request on 12-26 spent 185.5 s of its 238.9 s TTFT here, between
    ``gateway_admit`` and ``model_lease_start``, in no named stage at all)."""
    manager = _manager(app)
    paused: dict | None = getattr(manager, "paused", None)
    if paused is None or not paused.get("wait_s"):
        return paused
    until = float("inf") if background else time.monotonic() + paused["wait_s"]
    counted = 0 if background else 1
    manager.waiting_requests += counted
    began = time.monotonic()
    gone = scope.get(CLIENT_GONE_KEY) if scope is not None else None
    try:
        while paused is not None and time.monotonic() < until:
            if (
                getattr(app.state, "server_state", ServerState.RUNNING)
                != ServerState.RUNNING
            ):
                return None  # the shutdown guard answers
            if gone is not None and gone.is_set():
                # Nobody is going to read the answer (SPEC-131 item 7: one request of 12-26 was
                # held 2877 s through pauses and then answered 503 to a client that had left).
                return CLIENT_GONE
            await asyncio.sleep(PAUSE_POLL_S)
            paused = manager.paused
        return paused
    finally:
        manager.waiting_requests -= counted
        if scope is not None:
            state = scope.setdefault("state", {})
            state["paused_s"] = state.get("paused_s", 0.0) + (time.monotonic() - began)


class GatewayGuardsMiddleware:
    """Request-size limit, active-request counting, profile-capture and shutdown guards.

    Pure ASGI, in that order from the outside in. These were four ``@app.middleware("http")``
    functions; each BaseHTTPMiddleware layer re-pipes every streamed chunk through a memory
    stream and a task hop (~15 us per chunk and layer), which this one layer does not.
    """

    def __init__(self, app, max_request_size: int):
        self.app = app
        self.max_request_size = max_request_size

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        content_length = None
        for key, value in scope["headers"]:
            if key == b"content-length":
                content_length = value.decode("latin-1")
                break
        if content_length is not None:
            if not (content_length.isascii() and content_length.isdigit()):
                await _bad_content_length(path, content_length)(scope, receive, send)
                return
            if int(content_length) > self.max_request_size:
                await _too_large(path, content_length, self.max_request_size)(
                    scope, receive, send
                )
                return
        else:
            # Any request WITHOUT a Content-Length header (chunked transfer-encoding, HTTP/2
            # DATA frames, or a body with no declared length) must be byte-counted from the
            # stream: the header check above cannot bound it. A request WITH Content-Length
            # is bounded by the server to the declared length.
            try:
                _, receive = await read_body(
                    scope, receive, max_size=self.max_request_size
                )
            except BodyTooLarge as big:
                await _too_large(path, big.size, self.max_request_size)(
                    scope, receive, send
                )
                return
            except ClientDisconnected:
                return

        await self._tracked(scope, receive, send, path)

    async def _tracked(self, scope, receive, send, path):
        if not is_inference_path(path):
            await self._gated(scope, receive, send, path)
            return
        active.enter()
        counted = True

        def release() -> None:
            # Released when the response STARTS (not when its body finishes).
            nonlocal counted
            if not counted:
                return
            counted = False
            active.leave()

        async def counting_send(message):
            if message["type"] == "http.response.start":
                release()
            await send(message)

        try:
            await self._gated(scope, receive, counting_send, path)
        finally:
            release()

    async def _gated(self, scope, receive, send, path):
        if is_inference_path(path):
            from .request_class import says_background

            paused = await _wait_out_pause(
                scope["app"],
                says_background(dict(scope.get("headers") or [])),
                scope,
            )
            if paused is CLIENT_GONE:
                # the client left while it waited: end it, and let the log say 499 as it does for
                # every other request whose client went away
                await JSONResponse(
                    status_code=499,
                    content={"error": {"message": "Client disconnected"}},
                )(scope, receive, send)
                return
            if paused is not None:
                await paused_response(path, paused["reason"], paused["retry_after_s"])(
                    scope, receive, send
                )
                return
            try:
                from .routers.profiling import is_profile_capture_active

                if is_profile_capture_active():
                    await JSONResponse(
                        status_code=503,
                        content={
                            "error": {
                                "message": "Metal capture active — inference is serialized during profiling.",
                                "type": "server_error",
                                "code": "profile_capture_active",
                            }
                        },
                        headers={"Retry-After": "5"},
                    )(scope, receive, send)
                    return
            except ImportError:
                pass
        # Reads state from app.state (set by lifespan) instead of module globals,
        # because Starlette 1.0+ TestClient may not trigger lifespan for non-context usage.
        state = getattr(scope["app"].state, "server_state", ServerState.RUNNING)
        # Allow health/metrics even during shutdown
        if state != ServerState.RUNNING and not path.startswith(
            ("/health", "/metrics")
        ):
            await _shutdown_response(path)(scope, receive, send)
            return
        await self.app(scope, receive, send)
