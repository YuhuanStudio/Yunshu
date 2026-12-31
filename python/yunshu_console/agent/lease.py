"""The engine credential one agent session holds: inference only, for as long as the session lives.

The console's own credential may manage the engine. An agent and its commands can read what the agent is given, so where
that credential has admin rights the console makes an ``infer`` key for the session with it (``POST /v1/yunshu/keys``)
and deletes the key when the session ends. A key left by a console that was killed expires by itself.
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Awaitable, Callable

import httpx

from .harness import HarnessError

logger = logging.getLogger(__name__)

LIFE_S = 7 * 24 * 3600

Revoke = Callable[[], Awaitable[None]]


async def inference_credential(
    origin: str, credential: str, session: str
) -> tuple[str, Revoke | None]:
    """``(what the agent is given, how to take it back)``. ``""`` where the engine asks for nothing."""
    if not credential:
        return "", None
    headers = {"authorization": f"Bearer {credential}"}
    keys = f"{origin}/v1/yunshu/keys"
    try:
        async with httpx.AsyncClient(timeout=10) as c:
            if (await c.get(f"{origin}/v1/models")).status_code == 200:
                return "", None  # an open engine; a key would even lock it
            may = await c.get(keys, headers=headers)
            if may.status_code in (401, 403):
                return credential, None  # it cannot manage anything as it is
            may.raise_for_status()
            made = await c.post(
                keys,
                headers=headers,
                json={
                    "name": f"agent-{session}",
                    "scopes": ["infer"],
                    "expires": time.time() + LIFE_S,
                },
            )
            made.raise_for_status()
            row = made.json()
            secret, key_id = str(row["secret"]), str(row["id"])
    except (httpx.HTTPError, ValueError, KeyError) as e:
        raise HarnessError(
            f"The engine at {origin} did not make a key for this agent: {type(e).__name__}."
        ) from e

    async def revoke() -> None:
        with contextlib.suppress(httpx.HTTPError):
            async with httpx.AsyncClient(timeout=10) as c:
                done = await c.delete(f"{keys}/{key_id}", headers=headers)
                if done.status_code in (200, 404):
                    return
        logger.warning(
            "the key agent-%s was not deleted; it expires by itself", session
        )

    return secret, revoke
