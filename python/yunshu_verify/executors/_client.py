"""The one HTTP client helper of the executors: a POST that is a Fail unless the server answers 200.

``ctx.client`` is the session's httpx client (base URL, auth, hermetic proxy settings); executors never build their own.
"""

from __future__ import annotations

from typing import Any, cast

import httpx

from . import Ctx, Fail


def post_ok(
    ctx: Ctx, path: str, *, timeout: float | None = None, **kw: Any
) -> httpx.Response:
    """POST ``path`` (``json=`` / ``data=`` / ``files=`` pass through); a non-200 answer is a Fail naming it."""
    if timeout is not None:
        kw["timeout"] = timeout
    r: httpx.Response = ctx.client.post(path, **kw)
    if r.status_code != 200:
        raise Fail(f"POST {path} -> {r.status_code}: {r.text[:200]}")
    return r


def post_json(ctx: Ctx, path: str, body: dict, *, timeout: float | None = None) -> dict:
    return cast("dict[str, Any]", post_ok(ctx, path, json=body, timeout=timeout).json())
