"""Loopback predicates: one for a ``Host`` header / URL netloc, one for a socket peer address.

``is_loopback_host`` and ``is_local_host`` accept every spelling a browser can send in ``Host``
(``localhost.``, ``*.localhost``, ``127.1``, ``0x7f.1``, mapped ``::ffff:127.0.0.1``). ``is_loopback_peer`` is the
strict form for a socket peer address: a literal loopback IP or exactly ``localhost``.
"""

from __future__ import annotations

import ipaddress
import re
import socket
import subprocess
import sys
import time


def _split_host(value: str) -> str:
    """The host part of a ``Host`` header / URL netloc: lower case, no port, no brackets."""
    value = value.strip().lower()
    if value.startswith("["):
        return value[1 : value.find("]")] if "]" in value else value[1:]
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


_LEGACY_IPV4 = re.compile(r"^(?:0x[0-9a-f]+|[0-9]+)(?:\.(?:0x[0-9a-f]+|[0-9]+)){0,3}$")


def _ip_of(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """An IP literal, including the short IPv4 forms browsers and ``inet_aton`` accept (``127.1``)."""
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    if _LEGACY_IPV4.match(host):
        try:
            return ipaddress.IPv4Address(socket.inet_aton(host))
        except (OSError, ValueError):
            return None
    return None


def is_loopback_host(value: str) -> bool:
    """``localhost`` (also ``localhost.`` and ``*.localhost``) or a loopback IP literal."""
    host = _split_host(value).rstrip(".")
    if host == "localhost" or host.endswith(".localhost"):
        return True
    ip = _ip_of(host)
    if ip is None:
        return False
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback


def is_local_host(value: str) -> bool:
    """A loopback host, or the unspecified address (``0.0.0.0``, ``[::]``) that reaches this machine."""
    if is_loopback_host(value):
        return True
    ip = _ip_of(_split_host(value).rstrip("."))
    return ip is not None and ip.is_unspecified


def is_loopback_peer(host: str | None) -> bool:
    """A socket peer (or forwarded-for entry) that is a literal loopback IP or exactly ``localhost``."""
    h = (host or "").strip().strip("[]").lower()
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h.split("%")[0]).is_loopback
    except ValueError:
        return False


def is_internal_probe(scope) -> bool:
    """A probe of ours that asks not to be counted: ``X-Yunshu-Internal: 1`` from a direct loopback peer.
    A forwarded request is never one, whatever it says."""
    headers = dict(scope.get("headers") or [])
    peer = scope.get("client")
    return (
        headers.get(b"x-yunshu-internal") == b"1"
        and b"x-forwarded-for" not in headers
        and b"forwarded" not in headers
        and is_loopback_peer(peer[0] if peer else None)
    )


def is_own_address(host: str | None) -> bool:
    """``host`` is an IP address of one of this machine's interfaces (a socket can be bound to it)."""
    try:
        ip = ipaddress.ip_address((host or "").strip().strip("[]").split("%")[0])
    except ValueError:
        return False
    if ip.is_unspecified or ip.is_multicast:
        return False
    family = socket.AF_INET6 if ip.version == 6 else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_DGRAM) as probe:
            probe.bind((str(ip), 0))
    except OSError:
        return False
    return True


def is_this_machine_peer(host: str | None) -> bool:
    return is_loopback_peer(host) or is_own_address(host)


# (read at, name): the Bonjour name can be changed in System Settings while the server runs
_bonjour: list = [float("-inf"), ""]


def _bonjour_name() -> str:
    """macOS's LocalHostName (what ``<name>.local`` resolves), which may differ from ``gethostname()``."""
    if sys.platform != "darwin":
        return ""
    if time.monotonic() - _bonjour[0] >= 300:
        try:
            out = subprocess.run(
                ["/usr/sbin/scutil", "--get", "LocalHostName"],
                capture_output=True,
                text=True,
                timeout=2,
            )
            name = out.stdout.strip().lower() if out.returncode == 0 else ""
        except (OSError, subprocess.SubprocessError):
            name = ""
        _bonjour[:] = [time.monotonic(), name]
    return str(_bonjour[1])


def is_this_machine_name(value: str) -> bool:
    """A Host or Origin name that means this machine and that no other site can claim: loopback, one of its own
    addresses, or its own host name."""
    if is_local_host(value):
        return True
    name = _split_host(value).strip("[]").rstrip(".").lower()
    own = socket.gethostname().lower().rstrip(".")
    short = own.split(".")[0]
    if name in (own, short, f"{short}.local") or is_own_address(name):
        return True
    bonjour = _bonjour_name()
    return bool(bonjour) and name == f"{bonjour}.local"
