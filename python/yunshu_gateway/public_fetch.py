"""One https GET to a public address, for what the console looks up on the open web (icons, model facts): never a private
address, never another scheme, a bounded body, five redirects at most."""

from __future__ import annotations

import http.client
import ipaddress
import socket
import ssl
from urllib.parse import urljoin, urlsplit


class RefusedError(ValueError):
    """The server answered with something else than 200."""

    def __init__(self, status: int):
        super().__init__(f"the server answered {status}")
        self.status = status


class TooLargeError(ValueError):
    """The body is over the caller's limit."""


def get(url: str, limit: int) -> tuple[bytes, str]:
    """``(body, content type)``; ValueError for an address, status or size that is refused, OSError when unreachable."""
    for _ in range(5):
        u = urlsplit(url)
        if (
            u.scheme != "https"
            or not u.hostname
            or u.username
            or u.password
            or u.port not in (None, 443)
        ):
            raise ValueError("unsafe URL")
        addresses = socket.getaddrinfo(u.hostname, 443, type=socket.SOCK_STREAM)
        if not addresses or any(
            not ipaddress.ip_address(a[4][0]).is_global for a in addresses
        ):
            raise ValueError("non-public address")
        # Connect to the checked address, while verifying TLS against the original hostname.
        raw = socket.create_connection((str(addresses[0][4][0]), 443), timeout=5)
        conn = http.client.HTTPSConnection(u.hostname, timeout=5)
        try:
            conn.sock = ssl.create_default_context().wrap_socket(
                raw, server_hostname=u.hostname
            )
            path = u.path or "/"
            if u.query:
                path += "?" + u.query
            conn.request(
                "GET",
                path,
                headers={
                    "Host": u.hostname,
                    "Accept": "*/*",
                    "User-Agent": "Yunshu",
                },
            )
            response = conn.getresponse()
            if response.status in (301, 302, 303, 307, 308):
                location = response.getheader("Location")
                if not location:
                    raise ValueError("missing redirect")
                url = urljoin(url, location)
                continue
            if response.status != 200:
                raise RefusedError(response.status)
            data = response.read(limit + 1)
            if len(data) > limit:
                raise TooLargeError("response too large")
            return data, (response.getheader("Content-Type") or "").split(";")[
                0
            ].lower()
        finally:
            conn.close()
            raw.close()
    raise ValueError("too many redirects")
