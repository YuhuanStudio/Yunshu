"""Who counts as the person at this machine when no token proves it."""

from __future__ import annotations

import ipaddress

from fastapi import Request

from .net.loopback import is_loopback_peer


def local_operator(request: Request) -> bool:
    """The caller is the person at this machine, as far as one can tell without a token.

    True only for a direct loopback socket peer whose forwarded-for chain (the console process adds
    the browser's address), Host and Origin (a page on another site, or a DNS-rebound name) are all
    loopback. A LAN or remote browser behind the console, or a hostile web page, is not."""
    from urllib.parse import urlsplit

    client = getattr(request, "client", None)
    if client is None or not is_loopback_peer(client.host):
        return False
    headers = request.headers
    xff = headers.get("x-forwarded-for")
    if xff and not all(is_loopback_peer(h) for h in xff.split(",")):
        return False
    real = headers.get("x-real-ip")
    if headers.get("forwarded") or (real and not is_loopback_peer(real)):
        return False
    host = headers.get("host", "")
    if host:
        name = host.rsplit(":", 1)[0] if not host.endswith("]") else host
        if not is_loopback_peer(name):
            return False
    origin = headers.get("origin")
    if origin and origin != "null":
        if not is_loopback_peer(urlsplit(origin).hostname):
            return False
    elif origin == "null":
        return False
    return True


# what the console's pages call: its own routes, model loading and management, request cancel, diagnostics
_CONSOLE_PREFIXES = (
    "/v1/yunshu/",
    "/v1/models/load",
    "/v1/models/unload/",
    "/v1/requests/",
    "/debug/",
    "/metrics",
    "/api/copy",
    "/api/delete",
    "/api/pull",
)


def is_console_path(path: str) -> bool:
    return path.startswith(_CONSOLE_PREFIXES)


def local_console_route(request: Request, auth_token: str) -> bool:
    """Stored keys alone switch auth on, but must not lock the person at this machine out of the
    console (which has no key until they type one): a credential-less loopback caller reaches the
    console's own routes. Inference stays key-gated, and a static token gates everything."""
    if auth_token or not is_console_path(request.url.path):
        return False
    return local_operator(request)


def _own_address(request) -> bool:
    """This Mac browsing to its own LAN address: the connection's two ends are the same address."""
    client, server = getattr(request, "client", None), request.scope.get("server")
    if client is None or not server or client.host != server[0]:
        return False
    from urllib.parse import urlsplit

    from .middleware.host_guard import rebind_proof

    headers = request.headers
    if any(headers.get(h) for h in ("x-forwarded-for", "forwarded", "x-real-ip")):
        return False
    host = headers.get("host")
    origin = headers.get("origin")
    if host and not rebind_proof(host):
        return False
    return not origin or rebind_proof(urlsplit(origin).netloc or origin)


def this_mac(request) -> bool:
    """The caller is at this Mac: a loopback operator, or a browser using this Mac's own LAN address."""
    return local_operator(request) or _own_address(request)


def remote_caller(request) -> bool:
    """A caller known to be elsewhere (or a page this Mac was tricked into): it has a network address and is not
    ``this_mac``. An in-process or Unix-socket caller has no address and counts as local."""
    client = getattr(request, "client", None)
    if client is None:
        return False
    try:
        ipaddress.ip_address(client.host.split("%")[0])
    except ValueError:
        return False
    return not this_mac(request)
