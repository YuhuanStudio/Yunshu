"""The engine credential one agent session holds: inference only, for as long as the session lives.

The console's own credential may manage the engine. An agent and its commands can read what the agent is given, so where
that credential has admin rights the console registers a session secret with the engine
(``POST /v1/yunshu/session-secrets``): held in the engine's memory, inference only, no API key. It is registered again
while the session lives, which also restores it after an engine restart, revoked when the session ends, and lapses by
itself when the console is gone.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import secrets
from collections.abc import Awaitable, Callable

import httpx

from .harness import HarnessError

logger = logging.getLogger(__name__)

_PREFIX = "ys-session-"  # as the engine requires
_RENEW_S = 60.0  # well inside the engine's lifetime for one

Revoke = Callable[[], Awaitable[None]]


async def inference_credential(
    origin: str, credential: str, session: str
) -> tuple[str, Revoke | None]:
    """``(what the agent is given, how to take it back)``. ``""`` where the engine asks for nothing."""
    if not credential:
        return "", None
    headers = {"authorization": f"Bearer {credential}"}
    url = f"{origin}/v1/yunshu/session-secrets"
    secret = _PREFIX + secrets.token_urlsafe(32)

    async def post(path: str) -> httpx.Response:
        async with httpx.AsyncClient(timeout=10) as c:
            return await c.post(path, headers=headers, json={"secret": secret})

    try:
        async with httpx.AsyncClient(timeout=10) as c:
            if (await c.get(f"{origin}/v1/models")).status_code == 200:
                return "", None  # an open engine
        made = await post(url)
        if made.status_code in (401, 403):
            return credential, None  # it cannot manage anything as it is
        if made.status_code in (404, 405):
            raise HarnessError(
                f"The engine at {origin} is older than this console and cannot give an agent a credential of its own. "
                "Update the engine."
            )
        made.raise_for_status()
    except httpx.HTTPError as e:
        raise HarnessError(
            f"The engine at {origin} did not make a credential for this agent: {type(e).__name__}."
        ) from e

    async def keep() -> None:
        while True:
            await asyncio.sleep(_RENEW_S)
            with contextlib.suppress(httpx.HTTPError):
                await post(url)

    renewing = asyncio.create_task(keep())

    async def revoke() -> None:
        renewing.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await renewing
        try:
            (await post(f"{url}/revoke")).raise_for_status()
        except httpx.HTTPError:
            logger.warning(
                "the credential of agent session %s was not revoked; it lapses by itself",
                session,
            )

    return secret, revoke
