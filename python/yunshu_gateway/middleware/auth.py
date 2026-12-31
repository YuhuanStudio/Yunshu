"""Yunshu Gateway — single optional bearer-token auth middleware.

Authenticates requests via a single static bearer token (``YUNSHU_AUTH_TOKEN``).
This engine has one owner (the digital being Yunmo); API keys identify per-key
actors for usage and quotas, not separate tenants.

Security posture (unchanged, safe by default):
- Auth is enabled when ``YUNSHU_AUTH_TOKEN`` is set.
- Set ``YUNSHU_AUTH_DISABLED=true`` to disable auth (dev only).
- When no token is configured AND auth is not explicitly disabled, admin
  endpoints remain protected by their own ``_check_auth`` (deny by default);
  inference endpoints stay accessible.
- Health/docs endpoints remain public.

After authentication the caller's identity is stamped on ``request.state.actor`` /
``role`` and on ``current_actor`` (``request_tracker`` ownership,
stored-response / container ownership): the static token and auth-disabled single-user
mode are the owner (constant ``"owner"``, overridable via ``YUNSHU_ACTOR_IDENTITY``,
role ``"owner"``, admin); a managed key is ``key:<id>`` with role ``"admin"`` only when
it holds the admin scope, so one infer key cannot touch another key's objects.
"""

import contextlib
import json
import logging

from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from yunshu_common.token_compare import tokens_equal
from yunshu_engine import settings
from yunshu_gateway.error_envelope import ANTHROPIC_PATHS, format_error_response
from yunshu_gateway.local_operator import (
    ADMIN_KEY_MESSAGE,
    CROSS_ORIGIN_MESSAGE,
    cross_origin_write,
    is_console_path,
    local_console_route,
    local_operator,
    needs_admin_key,
    this_machine,
)
from yunshu_gateway.middleware import auth_lockout as lockout
from yunshu_gateway.middleware.body import (
    BODY_KEY,
    BodyTooLarge,
    ClientDisconnected,
    read_body,
    replay_receive,
)
from yunshu_gateway.security import key_store, outward, session_secrets
from yunshu_gateway.security.principal import (
    ADMIN_TOKEN,
    INTERNAL_HEADER,
    INTERNAL_KEY_HEADER,
    INTERNAL_SECRET,
    AuthFailureError,
    Principal,
    QuotaExceededError,
)

logger = logging.getLogger(__name__)

_KEY_PROBE_MAX_BYTES = 1024 * 1024  # a Tavily body that carries its key in ``api_key``


class _ErrorFormatter:
    """Format errors consistently per API family (OpenAI vs Anthropic)."""

    @staticmethod
    def auth_error(
        request: Request, message: str, status_code: int = 401
    ) -> JSONResponse:
        path = request.url.path
        # WWW-Authenticate header only valid on 401, NOT on 429
        headers = {"WWW-Authenticate": "Bearer"} if status_code == 401 else {}
        # Anthropic 429: include Retry-After header
        if status_code == 429:
            headers["Retry-After"] = "1"
        # MCP is JSON-RPC — a middleware-level auth/rate-limit denial on /v1/mcp
        # must return a JSON-RPC 2.0 error object, not the OpenAI envelope a JSON-RPC client
        # can't parse. id is null (no parsed body).
        if path.startswith("/tavily/") and path != "/tavily/mcp":
            return JSONResponse(
                status_code=status_code,
                content={"detail": {"error": message}},
                headers=headers,
            )
        if path in ("/v1/mcp", "/tavily/mcp"):
            return JSONResponse(
                status_code=status_code,
                content={
                    "jsonrpc": "2.0",
                    "error": {"code": -32600, "message": message},  # INVALID_REQUEST
                    "id": None,
                },
                headers=headers,
            )
        if path.startswith("/v1beta/"):
            from ..wire.errors import ErrorInfo, google_error

            return JSONResponse(
                status_code=status_code,
                content=google_error(ErrorInfo(status_code, message)),
                headers=headers,
            )
        if path in ANTHROPIC_PATHS:
            # Map per Anthropic's error-type contract — 429 → rate_limit_error.
            error_type = {
                401: "authentication_error",
                403: "permission_error",
                429: "rate_limit_error",
            }.get(status_code, "invalid_request_error")
            return JSONResponse(
                status_code=status_code,
                content={
                    "type": "error",
                    "error": {
                        "type": error_type,
                        "message": message,
                    },
                },
                headers=headers,
            )
        code = "invalid_api_key" if status_code == 401 else "rate_limit_exceeded"
        return JSONResponse(
            status_code=status_code,
            content={
                "error": {
                    "message": message,
                    "type": "authentication_error"
                    if status_code == 401
                    else "rate_limit_error",
                    "code": code,
                }
            },
            headers=headers,
        )


def _owner_identity() -> str:
    """Single-consumer owner identity, overridable via YUNSHU_ACTOR_IDENTITY."""
    return settings.get("YUNSHU_ACTOR_IDENTITY") or "owner"


def _auth_failed(
    request: Request, message: str, status: int = 401, *, count: bool = True
) -> Response:
    """A wrong credential: 429 once the client is over the limit, else count it and answer 401.

    ``count=False`` (no credential presented at all) answers 401 without counting or throttling."""
    if count and (wait := lockout.blocked(request)) is not None:
        return format_error_response(
            request.url.path,
            "Too many failed authentication attempts",
            429,
            code="too_many_auth_failures",
            retry_after=wait,
        )
    if count:
        lockout.record_failure(request)
    return _ErrorFormatter.auth_error(request, message, status)


def _stamp_identity(request: Request, principal=None) -> None:
    """Record who the request is (see the module docstring); ``None`` = the local owner."""
    if getattr(principal, "kind", None) == "anonymous":
        actor, role = principal.name, "anonymous"
    elif principal is not None and principal.kind == "session":
        actor, role = principal.name, "key"  # inference only, never the owner
    elif principal is not None and principal.key_id:
        actor = f"key:{principal.key_id}"
        role = "admin" if "admin" in principal.scopes else "key"
    else:
        actor, role = _owner_identity(), "owner"
    with contextlib.suppress(Exception):
        request.state.actor = actor
        request.state.role = role
    with contextlib.suppress(Exception):
        from yunshu_engine.request_tracker import current_actor

        current_actor.set(actor)


class AuthMiddleware:
    """Authenticate requests: the static bearer token and stored API keys (pure ASGI, so
    streamed chunks pass untouched). WebSockets are not handled here."""

    PUBLIC_PATHS = {
        "/health",
        "/health/live",
        "/health/ready",
        "/version",
        "/v1/yunshu/key-help",  # how to make a key, asked by a caller who has none
        "/docs",
        "/openapi.json",
        "/redoc",
        "/",
        "/console",
        "/favicon.ico",
    }
    # Prefixes that are always public (e.g., static assets)
    PUBLIC_PREFIXES = ("/static/", "/assets/", "/console/")

    def _is_auth_enabled(self) -> bool:
        if settings.get_bool("YUNSHU_AUTH_DISABLED"):
            return False
        _static = settings.get("YUNSHU_AUTH_TOKEN")
        if _static:
            return True
        from yunshu_gateway.security import key_store

        return (
            key_store.get_store().has_keys()
        )  # stored keys switch auth on, like a token

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope, receive)
        response, key_id = await self._admit(request)
        if response is not None:
            await response(scope, receive, send)
            return
        body = scope.get(BODY_KEY)
        if body is not None:  # read while looking for a body-borne api_key: replay it
            receive = replay_receive(body, receive)

        if key_id is None:
            await self.app(scope, receive, send)
            return
        # The key's concurrency slot is held until the response ends or aborts, unless the
        # route moved it to work that outlives the response (``slot_moved``: a background
        # response releases it when its generation ends).
        try:
            await self.app(scope, receive, send)
        finally:
            if not getattr(request.state, "slot_moved", False):
                key_store.get_store().release(key_id)

    async def _admit(self, request: Request) -> tuple[Response | None, str | None]:
        """``(error response, None)`` to refuse, else ``(None, key id whose slot to release or None)``."""
        # Public paths never need auth
        path = request.url.path
        if path in self.PUBLIC_PATHS:
            return None, None
        if any(path.startswith(p) for p in self.PUBLIC_PREFIXES):
            return None, None

        # CORS preflight (OPTIONS) must pass through without auth —
        # browsers send OPTIONS without Authorization headers, and the
        # CORSMiddleware (inner) needs to respond before any auth check.
        if request.method == "OPTIONS":
            return None, None

        # Check if auth is enabled; without it the one local user is the owner, and a caller from
        # the network is someone else (security/outward.py).
        if not self._is_auth_enabled():
            lan = outward.lan_in_open_mode(request)
            outward.mark(lan)
            if lan:
                _stamp_identity(
                    request, Principal("anonymous", frozenset(), None, outward.ACTOR)
                )
            else:
                _stamp_identity(request)
            return None, None
        outward.mark(False)

        auth_token = settings.get("YUNSHU_AUTH_TOKEN") or ""
        # A queued job's line (batches) runs as the key that submitted it.
        act_as = (
            request.headers.get(INTERNAL_KEY_HEADER, "")
            if tokens_equal(
                request.headers.get(INTERNAL_HEADER, ""),
                INTERNAL_SECRET,
            )
            else ""
        )
        if act_as == ADMIN_TOKEN.name:
            with contextlib.suppress(Exception):
                request.state.principal = ADMIN_TOKEN
            _stamp_identity(request)
            return None, None
        auth = request.headers.get("Authorization", "")
        # Anthropic SDKs send the key as x-api-key instead of a bearer token.
        api_key = request.headers.get("x-api-key", "")
        if not api_key and path.startswith("/v1beta/"):
            # Gemini SDKs send the key as x-goog-api-key, or as ?key= in a URL.
            api_key = request.headers.get(
                "x-goog-api-key", ""
            ) or request.query_params.get("key", "")

        if (
            path.startswith("/tavily/")
            and not auth
            and not api_key
            and request.method == "POST"
        ):
            try:
                # This layer runs before the request-size guard: bound the read, and a body too
                # large to be a key probe carries no key.
                raw, _ = await read_body(
                    request.scope, request.receive, max_size=_KEY_PROBE_MAX_BYTES
                )
                body = json.loads(raw)
                api_key = body.get("api_key", "") if isinstance(body, dict) else ""
                if not isinstance(api_key, str):
                    api_key = ""
            except (ValueError, TypeError, BodyTooLarge, ClientDisconnected):
                pass

        if act_as:
            token = ""
        elif auth.startswith("Bearer "):
            token = auth[7:]
        elif api_key:
            token = api_key
        elif local_console_route(request, auth_token):
            _stamp_identity(request)
            return None, None
        elif (
            not auth_token
            and is_console_path(path, request.method)
            and cross_origin_write(request)
            and this_machine(request)
        ):
            return _auth_failed(request, CROSS_ORIGIN_MESSAGE, 403, count=False), None
        else:
            message = "Missing or invalid Authorization header"
            if (
                not auth_token
                and needs_admin_key(path, request.method)
                and this_machine(request)
            ):
                message = ADMIN_KEY_MESSAGE
            return _auth_failed(request, message, count=False), None

        if path == "/v1/realtime/calls" and request.method == "POST":
            from ..realtime.client_secrets import lookup

            if lookup(token) is not None:
                lockout.succeeded(request)
                _stamp_identity(request)
                return None, None

        # Static token auth (constant-time comparison). The single consumer
        # authenticates with the one configured bearer token.
        if auth_token and token and tokens_equal(token, auth_token):
            lockout.succeeded(request)
            with contextlib.suppress(Exception):
                request.state.principal = ADMIN_TOKEN
            _stamp_identity(request)
            return None, None

        if token and (session := session_secrets.lookup(token)):
            lockout.succeeded(request)
            request.state.principal = session
            _stamp_identity(request, session)
            return None, None

        # Stored API keys: enabled / expiry, then quotas (429 + Retry-After).
        store = key_store.get_store()
        if store.locked():
            # no key can be checked: the person at this Mac keeps the console routes, to repair it
            if local_console_route(request, auth_token):
                _stamp_identity(request)
                return None, None
            return _auth_failed(request, key_store.locked_message, count=False), None
        if store.has_keys():
            try:
                principal = (
                    store.principal_by_id(act_as)
                    if act_as
                    else store.authenticate(token)
                )
                # an in-process loopback call rides the slot its outer request already
                # holds; a queued job's line has no outer request and is admitted
                internal = not act_as and tokens_equal(
                    request.headers.get(INTERNAL_HEADER, ""),
                    INTERNAL_SECRET,
                )
                if not internal:
                    store.admit(principal)
            except AuthFailureError as exc:
                return _auth_failed(request, str(exc), exc.status), None
            except QuotaExceededError as exc:
                return (
                    format_error_response(
                        request.url.path,
                        str(exc),
                        429,
                        code=f"{exc.which}_exceeded",
                        retry_after=exc.retry_after,
                    ),
                    None,
                )
            lockout.succeeded(request)
            request.state.principal = principal
            request.state.api_key_id = principal.key_id
            _stamp_identity(request, principal)
            if (
                "admin" in principal.scopes
                and is_console_path(path, request.method)
                and local_operator(request)
            ):
                # the person at this Mac was the owner here without a key; asking for one takes nothing away
                request.state.role = "owner"
            if internal:
                return None, None
            return None, principal.key_id

        return _auth_failed(request, "Invalid or missing API key"), None
