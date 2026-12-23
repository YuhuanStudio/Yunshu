"""Permission and ownership checks every gateway route shares.

``check_permission(request, permission)`` is the deny-by-default gate (static token, stored keys, local operator).
``is_admin(request)`` is the ONE admin rule for ownership decisions (stored responses, files, containers, batches,
conversations, cancel): with auth disabled, or with no token and no stored keys, the one local user is the admin;
otherwise the caller needs the ``admin`` scope. The auth middleware's legacy ``role="owner"`` stamp is on every
admitted request, infer-only keys included, so it grants nothing here.
"""

from __future__ import annotations

import logging

from fastapi import HTTPException, Request

from yunshu_engine import settings
from yunshu_gateway.local_operator import (
    CROSS_ORIGIN_MESSAGE,
    cross_origin_write,
    local_console_route,
    local_operator,
    this_machine,
)

logger = logging.getLogger(__name__)


_KEY_SUBPROTOCOL = "openai-insecure-api-key."  # browsers cannot set headers: OpenAI's WebSocket convention


def ws_origin_allowed(ws) -> bool:
    """A browser Origin must be one ``YUNSHU_CORS_ORIGINS`` lists (no Origin header = not a browser = allowed)."""
    origin = ws.headers.get("origin", "")
    if not origin:
        return True
    configured = settings.get("YUNSHU_CORS_ORIGINS")
    if configured == "*":
        return True
    allowed = {o.strip().rstrip("/") for o in configured.split(",") if o.strip()}
    return origin.rstrip("/") in allowed


def ws_credential(ws) -> str:
    """The credential of a WebSocket handshake: Authorization bearer, else the ``openai-insecure-api-key.<key>``
    subprotocol, else x-api-key, else ``?token=``."""
    got = ws.headers.get("authorization", "").removeprefix("Bearer ").strip()
    if not got:
        for proto in ws.scope.get("subprotocols", []):
            if proto.startswith(_KEY_SUBPROTOCOL):
                got = proto.removeprefix(_KEY_SUBPROTOCOL)
    return (
        got or ws.headers.get("x-api-key", "") or (ws.query_params.get("token") or "")
    )


def ws_accept_subprotocol(ws, preferred: str | None = None) -> str | None:
    """The subprotocol to echo on accept: ``preferred`` when offered, else the first offered one that is not the
    key carrier (a browser that offered subprotocols fails the handshake when none is accepted)."""
    offered = ws.scope.get("subprotocols", [])
    if preferred and preferred in offered:
        return preferred
    return next((p for p in offered if not p.startswith(_KEY_SUBPROTOCOL)), None)


def is_owner(request: Request) -> bool:
    """The caller is the owner (static token, or no auth / auth disabled), not a managed key."""
    return getattr(getattr(request, "state", None), "role", None) == "owner"


def check_permission(request: Request, permission: str) -> None:
    """Check auth on gateway endpoints (deny-by-default).

    Single-owner model: this enforces the static-token / stored-key contract.

    1. If YUNSHU_AUTH_DISABLED=true, allow (dev opt-in, logged at startup)
    2. If YUNSHU_AUTH_TOKEN is set, verify request actually presents it
       (applies to EVERY permission — setting a token locks the whole server)
    3. If no auth configured and not disabled (``local_operator``: a loopback caller, the console on
       this machine, may also use the admin / load routes; a remote one may not):
       - ``can_infer`` (inference endpoints) → ALLOW. A local drop-in OpenAI
         server must serve inference out of the box, like Ollama/LM Studio;
         the startup banner promises exactly this. Bind to localhost (default)
         or set a token to lock it down.
       - anything else (model load/unload + admin ops) → DENY (secure default).
    """
    if settings.get_bool("YUNSHU_AUTH_DISABLED"):
        return
    # Static token auth — must verify the request actually provides it.
    # When a token IS configured it gates everything, inference included.
    auth_token = settings.get("YUNSHU_AUTH_TOKEN")
    from yunshu_gateway.security import key_store

    store = key_store.get_store()
    if (auth_token is not None and auth_token) or store.has_keys():
        principal = getattr(getattr(request, "state", None), "principal", None)
        if principal is None:  # not through AuthMiddleware (direct call): resolve here
            auth = request.headers.get("Authorization", "")
            # Anthropic SDKs send the key as x-api-key instead of a bearer token.
            presented = (
                auth[7:]
                if auth.startswith("Bearer ")
                else request.headers.get("x-api-key")
                or request.headers.get("x-goog-api-key")
            )
            principal = key_store.principal_for(presented, auth_token)
        locked = store.locked()
        if (
            principal is None
            and (
                locked  # no key can be checked, so a stale one must not shut this Mac out
                or not (
                    request.headers.get("Authorization")
                    or request.headers.get("x-api-key")
                    or request.headers.get("x-goog-api-key")
                )
            )
            and local_console_route(request, auth_token or "")
        ):
            return  # the console on this machine (stored keys only, no static token)
        if principal is None and cross_origin_write(request) and this_machine(request):
            if not request.headers.get("Authorization"):
                raise HTTPException(status_code=403, detail=CROSS_ORIGIN_MESSAGE)
        if principal is None:
            raise HTTPException(
                status_code=401,
                detail=key_store.locked_message
                if locked
                else "Invalid or missing Authorization header",
                headers={"WWW-Authenticate": "Bearer"},
            )
        # An admin-scope key can do everything; an infer key only the inference routes.
        if "admin" in principal.scopes or (
            permission == "can_infer" and "infer" in principal.scopes
        ):
            return
        raise HTTPException(
            status_code=403,
            detail=f"This API key lacks the 'admin' scope required for {permission}",
        )
    # No auth configured and not explicitly disabled. Inference stays open
    # (matches the startup banner + the drop-in-local-server contract);
    # privileged ops fall through to deny-by-default.
    if permission == "can_infer" or local_operator(request):
        return
    if cross_origin_write(request) and this_machine(request):
        raise HTTPException(status_code=403, detail=CROSS_ORIGIN_MESSAGE)
    logger.warning(
        "Privileged endpoint (%s) access denied: no auth configured. "
        "Set YUNSHU_AUTH_TOKEN or YUNSHU_AUTH_DISABLED=true to control access.",
        permission,
    )
    raise HTTPException(
        status_code=401,
        detail="No authentication configured, and this request does not come from this machine. "
        "Set YUNSHU_AUTH_TOKEN or YUNSHU_AUTH_DISABLED=true.",
    )


def resolve_owner(request) -> str:
    """The calling actor for ownership of stored objects (``owner`` or ``key:<id>``); empty when unknown."""
    try:
        from yunshu_gateway.audit import resolve_actor

        return resolve_actor(request) or ""
    except Exception:
        return ""


def actor(request) -> tuple[str, bool]:
    """(owner, may-see-everything) for the per-handle routers: files, batches, containers, conversations."""
    return resolve_owner(request), is_admin(request)


_ADMIN_ROLES = ("admin", "system", "owner")


def is_admin(request) -> bool:
    """The one admin rule: auth disabled; else an admin-scope principal; else, with no token and no stored keys
    (the one local user), the middleware's role stamp (``owner`` on every admitted request there is); else the
    ``admin`` permission check (a stamp grants nothing once keys or a token exist)."""
    from .security import key_store

    if settings.get_bool("YUNSHU_AUTH_DISABLED"):
        return True
    principal = getattr(getattr(request, "state", None), "principal", None)
    if principal is not None:
        return "admin" in principal.scopes
    if not settings.get("YUNSHU_AUTH_TOKEN") and not key_store.get_store().has_keys():
        # the same test check_permission applies in this state: the one local user is the admin,
        # a remote caller of a server bound off loopback is not (the role stamp is on every request)
        role = str(getattr(getattr(request, "state", None), "role", "") or "").lower()
        return (role in _ADMIN_ROLES or role.endswith("admin")) and local_operator(
            request
        )
    try:
        check_permission(request, "admin")
    except HTTPException:
        return False
    return True
