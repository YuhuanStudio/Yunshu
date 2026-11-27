"""Failed-authentication backoff, per client address."""

import ipaddress
import threading
import time
from collections import deque

from starlette.requests import Request

from yunshu_engine import settings

# Failed-auth backoff: a client address that presents a WRONG credential _FAIL_LIMIT times within
# _FAIL_WINDOW_S gets 429 + Retry-After on further wrong credentials until the oldest failure ages
# out. Only presented-but-wrong credentials count (a missing header is not a guess) and a correct
# credential is always admitted and resets that client's counter, so a stale key on one machine
# cannot lock the owner out. Loopback clients are exempt. The peer address is used; X-Forwarded-For
# (its last entry, appended by the proxy) only when the peer is loopback or listed in YUNSHU_TRUSTED_PROXIES.
_FAIL_LIMIT = 20
_FAIL_WINDOW_S = 60.0
_FAIL_MAX_CLIENTS = 4096
failures: dict[str, deque] = {}
failures_lock = threading.Lock()


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def client_ip(request: Request) -> str | None:
    """The peer IP, or None for loopback and non-IP peers (Unix socket, in-process): never throttled."""
    client = getattr(request, "client", None)
    host = client.host if client else ""
    # A loopback peer is a process on this machine (the console proxy, tailscale serve, ssh -L) that
    # appends the real client last; without this a LAN caller behind the console is "loopback" and
    # can guess keys without limit.
    if host and (host in settings.get("YUNSHU_TRUSTED_PROXIES") or _is_loopback(host)):
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded.strip():
            host = forwarded.split(",")[-1].strip()
    try:
        return None if ipaddress.ip_address(host).is_loopback else host
    except ValueError:
        return None


def succeeded(request: Request) -> None:
    """A correct credential clears this client's failure count."""
    ip = client_ip(request)
    if ip is not None:
        with failures_lock:
            failures.pop(ip, None)


def blocked(request: Request) -> int | None:
    """Seconds to wait when this client has failed authentication too often, else None."""
    ip = client_ip(request)
    if ip is None:
        return None
    now = time.monotonic()
    with failures_lock:
        q = failures.get(ip)
        if q is None:
            return None
        while q and now - q[0] > _FAIL_WINDOW_S:
            q.popleft()
        if not q:
            del failures[ip]
            return None
        if len(q) >= _FAIL_LIMIT:
            return int(_FAIL_WINDOW_S - (now - q[0])) + 1
    return None


def record_failure(request: Request) -> None:
    """Count one wrong credential from this client (loopback and non-IP peers are never counted)."""
    ip = client_ip(request)
    if ip is not None:
        now = time.monotonic()
        with failures_lock:
            if len(failures) >= _FAIL_MAX_CLIENTS and ip not in failures:
                for k in [
                    k for k, q in failures.items() if now - q[-1] > _FAIL_WINDOW_S
                ]:
                    del failures[k]
                if len(failures) >= _FAIL_MAX_CLIENTS:  # all recent: drop the oldest
                    del failures[next(iter(failures))]
            failures.setdefault(ip, deque(maxlen=_FAIL_LIMIT)).append(now)
