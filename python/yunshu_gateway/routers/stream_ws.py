"""Text-API WebSocket endpoints (see yunshu_gateway/ws_transport.py)."""

from __future__ import annotations

from fastapi import APIRouter, WebSocket

from yunshu_engine import settings

from .. import auth_guard
from ..ws_transport import Connection

router = APIRouter()


async def _admit(ws: WebSocket) -> bool:
    """Origin and bearer checks *before* the upgrade, so a rejected client gets
    an HTTP 403 handshake failure (what the OpenAI SDK and browsers expect)."""
    if not auth_guard.ws_origin_allowed(ws):
        await ws.close(code=1008)
        return False
    from yunshu_gateway.security import key_store

    token = settings.get("YUNSHU_AUTH_TOKEN")
    if (token or key_store.get_store().has_keys()) and not settings.get_bool(
        "YUNSHU_AUTH_DISABLED"
    ):
        got = auth_guard.ws_credential(ws)
        # the static token or a stored API key with inference rights (as realtime does)
        principal = key_store.principal_for(got, token)
        if principal is None or not ({"infer", "admin"} & principal.scopes):
            await ws.close(code=1008)
            return False
    return True


@router.websocket("/v1/stream")
async def stream_socket(ws: WebSocket):
    """Multiplexed streaming for chat.completions / completions / responses / messages."""
    if not await _admit(ws):
        return
    await ws.accept(subprotocol=auth_guard.ws_accept_subprotocol(ws))
    await Connection(ws, "yunshu").run()


@router.websocket("/v1/responses")
async def responses_socket(ws: WebSocket):
    """OpenAI Responses WebSocket mode: response.create in, response.* events out."""
    if not await _admit(ws):
        return
    await ws.accept(subprotocol=auth_guard.ws_accept_subprotocol(ws))
    await Connection(ws, "responses").run()
