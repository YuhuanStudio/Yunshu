"""Local cache and constrained public icon lookup for the console."""

from __future__ import annotations

import hashlib
import http.client
import ipaddress
import json
import re
import socket
import ssl
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from yunshu_engine import settings

from ...auth_guard import check_permission

router = APIRouter(tags=["yunshu"])
MAX_BYTES = 512 * 1024
OWNER = re.compile(r"[A-Za-z0-9_.-]{1,96}\Z")
HOST = re.compile(
    r"(?=.{1,253}\Z)(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,63}\Z"
)


def valid_name(kind: str, name: str) -> bool:
    return (
        bool(OWNER.fullmatch(name) and name not in {".", ".."})
        if kind == "hf"
        else bool(kind == "site" and HOST.fullmatch(name))
    )


def _get(url: str, limit: int) -> tuple[bytes, str]:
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
                    "User-Agent": "Yunshu-icon-cache",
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
                raise ValueError("upstream error")
            data = response.read(limit + 1)
            if len(data) > limit:
                raise ValueError("response too large")
            return data, (response.getheader("Content-Type") or "").split(";")[
                0
            ].lower()
        finally:
            conn.close()
            raw.close()
    raise ValueError("too many redirects")


_LINK = re.compile(r"<link\b[^>]*>", re.IGNORECASE)
_REL_ICON = re.compile(r"""\brel\s*=\s*["']?[^"'>]*\bicon\b""", re.IGNORECASE)
_HREF = re.compile(r"""\bhref\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s>]+))""", re.IGNORECASE)
PAGE_BYTES = 256 * 1024


def _page_icon_urls(name: str) -> list[str]:
    """The icons a site's home page declares with ``<link rel="icon">``, best first (https only)."""
    try:
        data, content_type = _get(f"https://{name}/", PAGE_BYTES)
    except (OSError, ValueError, http.client.HTTPException):
        return []
    if "html" not in content_type:
        return []
    html = data.decode("utf-8", errors="ignore")
    urls: list[str] = []
    for tag in _LINK.findall(html):
        if not _REL_ICON.search(tag):
            continue
        href = _HREF.search(tag)
        if not href:
            continue
        url = urljoin(
            f"https://{name}/", href.group(1) or href.group(2) or href.group(3)
        )
        if url.startswith("https://") and url not in urls:
            urls.append(url)
    return urls[:3]


def _lookup(kind: str, name: str) -> tuple[bytes, str] | None:
    urls = (
        [
            f"https://huggingface.co/api/{category}/{name}/avatar"
            for category in ("organizations", "users")
        ]
        if kind == "hf"
        else [f"https://{name}/favicon.ico"]
    )
    for step in range(2):
        for url in urls:
            try:
                data, content_type = _get(url, MAX_BYTES)
                if kind == "hf":
                    data, content_type = _get(json.loads(data)["avatarUrl"], MAX_BYTES)
                if (
                    content_type.startswith("image/")
                    and content_type != "image/svg+xml"
                ):
                    return data, content_type
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                http.client.HTTPException,
            ):
                continue
        # A site with no /favicon.ico names its icon in the home page: look there once.
        if kind != "site" or step:
            break
        urls = _page_icon_urls(name)
    return None


def resolve(
    kind: str, name: str, cache_dir: Path, enabled: bool
) -> tuple[bytes, str] | None:
    key = hashlib.sha256(f"{kind}/{name.lower()}".encode()).hexdigest()
    meta, data = cache_dir / f"{key}.json", cache_dir / f"{key}.bin"
    try:
        record = json.loads(meta.read_text())
        if record.get("type"):
            return data.read_bytes(), record["type"]
        if time.time() - record["time"] < 86400:
            return None
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if not enabled:
        return None
    result = _lookup(kind, name)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if result:
        data.write_bytes(result[0])
    meta.write_text(
        json.dumps({"time": time.time(), "type": result[1] if result else None})
    )
    return result


@router.get("/yunshu/icons/{kind}/{name}")
def icon(kind: str, name: str, request: Request) -> Response:
    check_permission(request, "can_infer")
    if not valid_name(kind, name):
        raise HTTPException(status_code=400, detail="Invalid icon name")
    result = resolve(
        kind,
        name,
        settings.state_dir() / "cache" / "icons",
        settings.get_bool("YUNSHU_ICON_LOOKUP"),
    )
    if not result:
        raise HTTPException(status_code=404, detail="Icon unavailable")
    return Response(
        result[0],
        media_type=result[1],
        headers={"Cache-Control": "public, max-age=31536000"},
    )
