"""Who counts as the person at this machine when no token proves it."""

from __future__ import annotations

import ipaddress

from fastapi import Request

from .net.loopback import is_this_machine_name, is_this_machine_peer


def local_operator(request: Request) -> bool:
    """The caller is the person at this machine, as far as one can tell without a token.

    True only when the socket peer is this machine (loopback, or one of its own addresses: its browser using the
    LAN address), every address of the forwarded-for chain (the console process adds the browser's) is too, and
    Host and Origin name this machine. A LAN or remote browser behind the console, or a hostile web page, is not.
    No header can turn a remote peer into this machine."""
    from urllib.parse import urlsplit

    client = getattr(request, "client", None)
    if client is None or not is_this_machine_peer(client.host):
        return False
    headers = request.headers
    xff = headers.get("x-forwarded-for")
    if xff and not all(is_this_machine_peer(h.strip()) for h in xff.split(",")):
        return False
    real = headers.get("x-real-ip")
    if headers.get("forwarded") or (real and not is_this_machine_peer(real)):
        return False
    host = headers.get("host", "")
    if host and not is_this_machine_name(host):
        return False
    origin = headers.get("origin")
    if origin == "null":
        return False
    return not origin or is_this_machine_name(urlsplit(origin).netloc)


# what the console's pages call: its own routes, model loading, diagnostics (reads) and request cancel. Managing
# model files (``/api/copy|delete|pull``) asks for a key: any program on this Mac can reach a loopback port.
_CONSOLE_PREFIXES = ("/v1/yunshu/", "/v1/models/load", "/v1/models/unload/")


def is_console_path(path: str, method: str = "GET") -> bool:
    if path.startswith(_CONSOLE_PREFIXES):
        return True
    if path.startswith("/debug/"):
        return method in ("GET", "HEAD")
    return method == "DELETE" and path.startswith("/v1/requests/")


def local_console_route(request: Request, auth_token: str) -> bool:
    """Stored keys alone switch auth on, but must not lock the person at this machine out of the
    console (which has no key until they type one): a credential-less loopback caller reaches the
    console's own routes. Inference stays key-gated, and a static token gates everything."""
    if auth_token or not is_console_path(
        request.url.path, getattr(request, "method", "GET")
    ):
        return False
    return local_operator(request)


def remote_caller(request) -> bool:
    """A caller known to be elsewhere (or a page this Mac was tricked into): it has a network address and is not
    ``local_operator``. An in-process or Unix-socket caller has no address and counts as local."""
    client = getattr(request, "client", None)
    if client is None:
        return False
    try:
        ipaddress.ip_address(client.host.split("%")[0])
    except ValueError:
        return False
    return not local_operator(request)
