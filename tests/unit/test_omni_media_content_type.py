"""An omni media URL without an extension gets its temp-file suffix from the response Content-Type."""

from __future__ import annotations

import asyncio
import os

import pytest

from yunshu_engine import netguard
from yunshu_gateway.routers import omni


@pytest.mark.parametrize(
    "url,ctype,kind,suffix",
    [
        ("https://cdn.example/sig?x=1", "audio/mpeg", "audio", ".mp3"),
        ("https://cdn.example/clip", "video/webm", "video", ".webm"),
        ("https://cdn.example/a/b.png", "image/jpeg", "image", ".jpg"),
        ("https://cdn.example/x", "application/octet-stream", "audio", ".wav"),
    ],
)
def test_suffix_follows_content_type(monkeypatch, url, ctype, kind, suffix):
    async def fake(u, path, *, info=None, **kw):
        with open(path, "wb") as fh:
            fh.write(b"x")
        info["content_type"] = ctype
        return 1

    monkeypatch.setattr(netguard, "download_to_file", fake)
    tmp: list[str] = []
    try:
        path = asyncio.run(omni._download_media(url, kind, tmp))
        assert path.endswith(suffix)
        assert os.path.exists(path) and tmp == [path]
    finally:
        for p in tmp:
            if os.path.exists(p):
                os.unlink(p)
