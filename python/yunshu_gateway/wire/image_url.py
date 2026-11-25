"""SSRF screen for image URLs in request messages (moved from routers/chat.py)."""

from __future__ import annotations


def is_safe_image_url(url: str) -> bool:
    """Check if an image URL uses a safe scheme and does not target internal hosts.

    Blocks SSRF attacks by rejecting:
    - Non-http/https/data schemes
    - Private IPs (10.x, 172.16-31.x, 192.168.x)
    - Loopback (127.x, localhost)
    - Link-local (169.254.x, fe80::)
    - Cloud metadata (169.254.169.254)

    NB: uses urllib.parse instead of a custom regex so port-bearing
    URLs like http://127.0.0.1:8000/ are also classified correctly
    (the earlier regex greedily captured "127.0.0.1:8000" as the IP
    and then failed ipaddress.ip_address(), silently allowing the URL).
    """
    if not url:
        return True
    _SAFE_SCHEMES = ("http", "https", "data")
    url_stripped = url.strip()
    url_lower = url_stripped.lower()
    if url_lower.startswith("data:"):
        return True  # data: URLs are inline, no network fetch
    from urllib.parse import urlparse

    try:
        parsed = urlparse(url_stripped)
    except Exception:
        return False
    if parsed.scheme.lower() not in _SAFE_SCHEMES:
        return False
    # urlparse handles IPv6 brackets, port stripping, userinfo, etc.
    hostname = (parsed.hostname or "").lower()
    if not hostname:
        return False
    # Block obvious internal hostnames
    if hostname in ("localhost", "localhost.localdomain", "ip6-localhost"):
        return False
    # IPv6 link-local hostnames carry a "%zone" suffix
    hostname_for_ip = hostname.split("%", 1)[0]
    import ipaddress

    try:
        ip = ipaddress.ip_address(hostname_for_ip)
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            return False
    except ValueError:
        pass  # hostname, not IP — allow
    return True
