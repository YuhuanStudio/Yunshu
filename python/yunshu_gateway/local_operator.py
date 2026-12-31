"""Who counts as the person at this machine when no token proves it."""

from __future__ import annotations

import ipaddress

from fastapi import Request

from yunshu_engine import settings

from .net.loopback import (
    is_loopback_peer,
    is_this_machine_name,
    is_this_machine_peer,
)

_READS = frozenset({"GET", "HEAD", "OPTIONS"})
CROSS_ORIGIN_MESSAGE = (
    "Refused: this page was not served from the address it is writing to (its Origin differs from Host), so it "
    "does not count as the person at this Mac. Use the console's own page, or send an admin key."
)


# headers only a proxy adds. ``X-Forwarded-For`` and ``X-Real-IP`` are read below: the console adds the first.
_PROXY_HEADERS = frozenset(
    {
        "via",
        "cf-connecting-ip",
        "cf-ray",
        "cf-visitor",
        "true-client-ip",
        "x-client-ip",
        "x-cluster-client-ip",
        "x-original-forwarded-for",
        "x-envoy-external-address",
        "fastly-client-ip",
        "tailscale-user-login",
    }
)


def came_through_proxy(headers) -> bool:
    """A header says a proxy passed this request on, so the peer's address says nothing about who sent it."""
    for name in headers:
        key = name.lower()
        if key in _PROXY_HEADERS:
            return True
        if key.startswith("x-forwarded-") and key != "x-forwarded-for":
            return True
    return False


def exposed_bind(host: str | None) -> bool:
    """Whether a server listening on ``host`` is reachable from other machines."""
    name = (host or "127.0.0.1").strip().lower()
    return bool(name) and name != "localhost" and not is_loopback_peer(name)


def owner_rule() -> str:
    """One line for the start log and ``yunshu doctor``: who counts as the owner of this server."""
    if settings.get("YUNSHU_BEHIND_PROXY"):
        return (
            "Owner: only a caller with the admin token or an admin key "
            "(YUNSHU_BEHIND_PROXY is on: no address makes an owner)."
        )
    token = (
        "the admin token or an admin key; the console lends the token to "
        if settings.get("YUNSHU_AUTH_TOKEN")
        else ""
    )
    return (
        f"Owner: {token}any program or account on this Mac that connects directly. "
        "Behind a proxy or tunnel set YUNSHU_BEHIND_PROXY=1."
    )


def cross_origin_write(conn) -> bool:
    """A write (or a socket, which can write) sent by a page of another origin, e.g. a local web app on another
    port. A program that is not a browser sends no Origin."""
    from urllib.parse import urlsplit

    scope = getattr(conn, "scope", None) or {}
    if scope.get("type") != "websocket" and getattr(conn, "method", "GET") in _READS:
        return False
    origin = conn.headers.get("origin")
    if not origin:
        return False
    scheme = scope.get("scheme") or "http"
    scheme = {"ws": "http", "wss": "https"}.get(scheme, scheme)

    def address(url: str) -> tuple[str, str, int]:
        parsed = urlsplit(url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or parsed.path not in ("", "/")
        ):
            raise ValueError("not an origin")
        # Browser origins preserve a trailing dot: localhost and localhost. are different origins.
        return (
            parsed.scheme,
            parsed.hostname,
            parsed.port or (443 if parsed.scheme == "https" else 80),
        )

    try:
        return address(origin) != address(f"{scheme}://{conn.headers.get('host', '')}")
    except ValueError:
        return True


def local_operator(request: Request) -> bool:
    """The person at this machine (``this_machine``), and not a page of another origin writing."""
    return this_machine(request) and not cross_origin_write(request)


def this_machine(request: Request) -> bool:
    """The caller is on this machine, as far as one can tell without a token.

    True only when the socket peer is this machine (loopback, or one of its own addresses: its browser using the
    LAN address), every address of the forwarded-for chain (the console process adds the browser's) is too, and
    Host and Origin name this machine. A LAN or remote browser behind the console, or a hostile web page, is not.
    No header can turn a remote peer into this machine. A request a proxy passed on is not this machine, and
    with ``YUNSHU_BEHIND_PROXY`` none is: there the address is the proxy's."""
    from urllib.parse import urlsplit

    if settings.get("YUNSHU_BEHIND_PROXY"):
        return False
    client = getattr(request, "client", None)
    if client is None or not is_this_machine_peer(client.host):
        return False
    headers = request.headers
    if came_through_proxy(headers):
        return False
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


# what the console's pages call: its own routes, model loading, diagnostics (reads), request cancel and class. Managing
# model files (``/api/copy|delete|pull``) asks for a key: any program on this Mac can reach a loopback port.
_CONSOLE_PREFIXES = ("/v1/yunshu/", "/v1/models/load", "/v1/models/unload/")


def is_console_path(path: str, method: str = "GET") -> bool:
    if path.startswith(_CONSOLE_PREFIXES):
        return True
    if path.startswith("/debug/"):
        return method in ("GET", "HEAD")
    return method in ("DELETE", "PATCH") and path.startswith("/v1/requests/")


ADMIN_KEY_MESSAGE = (
    "An admin API key exists, so keys, settings, CORS and model registration ask for it on this Mac too. "
    "Send it as a bearer token (the console asks for it); `yunshu keys create console --scope admin` makes a new one."
)


def is_guarded_write(path: str, method: str) -> bool:
    """A write that decides who else may call the engine and what it runs. Any local program reaches a loopback
    port, so it takes the caller's own admin credential as soon as one exists."""
    if method in _READS:
        return False
    path = path.rstrip("/")
    if method == "POST" and path == "/v1/yunshu/downloads":
        guarded = True  # a finished download registers the model by itself
    elif path in ("/v1/yunshu/config", "/v1/yunshu/cors"):
        guarded = True
    else:
        guarded = any(
            path == p or path.startswith(p + "/")
            for p in ("/v1/yunshu/keys", "/v1/yunshu/models/register", "/v1/yunshu/mcp")
        )
    return guarded


def needs_admin_key(path: str, method: str) -> bool:
    """``is_guarded_write`` with a working admin key on this server: no longer free for this Mac."""
    if not is_guarded_write(path, method):
        return False
    from .security import key_store

    return key_store.get_store().has_admin_key()


def local_console_route(request: Request, auth_token: str) -> bool:
    """Stored keys alone switch auth on, but must not lock the person at this machine out of the
    console (which has no key until they type one): a credential-less loopback caller reaches the
    console's own routes. Inference stays key-gated, and a static token gates everything."""
    if auth_token or not is_console_path(
        request.url.path, getattr(request, "method", "GET")
    ):
        return False
    if needs_admin_key(request.url.path, getattr(request, "method", "GET")):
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
    return not this_machine(request)
