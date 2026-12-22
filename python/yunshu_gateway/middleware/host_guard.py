"""Host / Origin validation for a loopback-bound server (pure ASGI).

A server on 127.0.0.1 without a token trusts whoever can reach the socket, and a web page
can reach it: DNS rebinding makes ``http://attacker.example:8000`` resolve to 127.0.0.1
(same origin, so CORS does not apply), and a cross-site ``text/plain`` POST needs no
preflight and still runs the route. Two checks close both:

- **Host**: when the server is bound to a loopback address, a request whose ``Host`` is not
  a loopback name or IP gets 403. Accepted: ``localhost`` (also ``localhost.`` and
  ``*.localhost``), any 127.0.0.0/8 form (``127.0.0.1``, ``127.1``, ``0x7f.1``), ``[::1]`` and
  its mapped form, and the unspecified address (``0.0.0.0``, ``[::]``: connecting to it reaches
  this machine, and a rebinding page cannot make a browser send it for an attacker name), any
  port. ``host.docker.internal`` is NOT accepted: a container reaches the host's loopback
  server through it only if the server listens beyond loopback, and then this check is off.
  A reverse proxy, ``tailscale serve`` or ``ssh -L`` that forwards a public ``Host`` to a
  loopback server needs that name in ``YUNSHU_ALLOWED_HOSTS`` (which also turns the check on for
  any bind address).
- **Origin**: a state-changing request carrying an ``Origin`` that is not loopback, not the
  request's own origin, and not in ``YUNSHU_CORS_ORIGINS`` gets 403. An entry of that setting
  matches exactly, or as ``scheme://*`` for every origin of a scheme (``vscode-webview://*``,
  ``app://*`` for Electron renderers). ``Origin: null`` (sandboxed iframe, ``file://``) is always
  refused. Requests that carry credentials (``Authorization`` / ``x-api-key``) are exempt: a
  cross-site page cannot add those headers without a preflight, which the CORS layer already
  decides.
"""

from __future__ import annotations

import ipaddress
import socket
from typing import Any
from urllib.parse import urlsplit

from yunshu_engine import settings
from yunshu_gateway.error_envelope import format_error_response
from yunshu_gateway.net.loopback import _split_host, is_local_host, is_loopback_host

_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_LOOPBACK_BINDS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})


def _server_is_loopback_socket(scope: dict) -> bool:
    server = scope.get("server")
    if not server or not isinstance(server[0], str):
        return False
    try:
        return ipaddress.ip_address(server[0]).is_loopback
    except ValueError:
        return False


def _allowed_hosts() -> frozenset[str]:
    return frozenset(
        _split_host(h).rstrip(".")
        for h in (settings.get("YUNSHU_ALLOWED_HOSTS") or ())
        if h.strip()
    )


def rebind_proof(name: str) -> bool:
    """A host name a web page cannot point at this machine through its own DNS: a loopback name, an IP
    literal, this machine's own name, or one the operator listed in ``YUNSHU_ALLOWED_HOSTS``."""
    if is_local_host(name):
        return True
    host = _split_host(name).rstrip(".")
    try:
        ipaddress.ip_address(host.split("%")[0])
        return True
    except ValueError:
        pass
    own = socket.gethostname().lower().rstrip(".")
    short = own.split(".")[0]
    extra = _allowed_hosts()
    return "*" in extra or host in extra or host in (own, short, f"{short}.local")


def host_ok(host_header: str | None, scope: dict, bind: str | None = None) -> bool:
    """Whether the ``Host`` header passes (True when no check applies). ``bind`` is the address this
    listener is bound to; None means the engine's (``YUNSHU_HOST``)."""
    extra = _allowed_hosts()
    if "*" in extra:
        return True
    if not extra:
        bound = (bind or settings.get("YUNSHU_HOST") or "127.0.0.1").strip().lower()
        # The socket test keeps in-process clients (TestClient, Unix sockets) out of the check.
        if bound not in _LOOPBACK_BINDS or not _server_is_loopback_socket(scope):
            return True
    if not host_header:
        return True  # HTTP/1.0 without Host: not a browser
    return is_local_host(host_header) or _split_host(host_header).rstrip(".") in extra


def origin_ok(origin: str, host_header: str | None) -> bool:
    """Whether a cross-origin-capable request from ``origin`` may change state."""
    from .live_cors import current_origins

    if (
        origin.strip().lower() == "null"
    ):  # sandboxed iframe, file://: never a known origin
        return False
    allowed = current_origins()
    if "*" in allowed or origin in allowed:
        return True
    parts = urlsplit(origin)
    # custom schemes (Electron app://, vscode-webview://<random id>) listed as "scheme://*"
    if parts.scheme and f"{parts.scheme.lower()}://*" in (o.lower() for o in allowed):
        return True
    netloc = parts.netloc
    if not netloc:  # garbage
        return False
    if is_loopback_host(netloc):
        return True
    return bool(host_header) and netloc.lower() == (host_header or "").lower()


class HostGuardMiddleware:
    def __init__(self, app: Any, bind: str | None = None) -> None:
        self.app = app
        self.bind = bind

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        kind = scope["type"]
        if kind not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = {k: v for k, v in scope["headers"] if k in (b"host", b"origin")}
        host = headers.get(b"host", b"").decode("latin-1") or None
        reason = None
        if not host_ok(host, scope, self.bind):
            shown = (host or "")[:100]
            reason = (
                f"Invalid Host header {shown!r}: this server answers loopback names only; "
                "add the name to YUNSHU_ALLOWED_HOSTS to serve it (reverse proxy, "
                "tailscale serve, ssh -L)"
            )
        elif kind == "http" and scope["method"] not in _SAFE_METHODS:
            origin = headers.get(b"origin", b"").decode("latin-1")
            if (
                origin
                and not any(
                    k in (b"authorization", b"x-api-key", b"x-goog-api-key")
                    for k, _ in scope["headers"]
                )
                and not origin_ok(origin, host)
            ):
                reason = "Cross-origin request refused"
        if reason is None:
            await self.app(scope, receive, send)
        elif kind == "websocket":
            await send({"type": "websocket.close", "code": 1008})
        else:
            response = format_error_response(
                scope["path"], reason, 403, code="forbidden_origin"
            )
            await response(scope, receive, send)
